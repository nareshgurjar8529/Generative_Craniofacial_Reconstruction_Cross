import torch
from cldm.model import create_model, load_state_dict
import pytorch_lightning as pl
import os
import json
import einops
import torch.nn.functional as F
from pathlib import Path


class MyControlNet(pl.LightningModule):
    """
    MyControlNet — Identity-preserving Craniofacial Reconstruction with Diffusion Models.

    Identity Loss:
        Uses ArcFace (InceptionResnetV1 pretrained on VGGFace2) + LPIPS (VGG) hybrid.
        ArcFace directly optimizes the same embedding space used in evaluation,
        guaranteeing training improvements translate to higher retrieval scores.
        PiPNet has been fully removed (pretrained weights unavailable).
    """

    def __init__(self, bs, use_identity_loss, sd_file,
                 gpu_id=0, show_params=False,
                 lambda_noise=1.0,
                 lambda_identity=0.20):
        super().__init__()
        self.automatic_optimization = False

        # ── Config ────────────────────────────────────────────────────────────
        self.bs = bs
        self.gpu_id = gpu_id
        self.use_identity_loss = use_identity_loss
        self.lambda_noise = lambda_noise
        self.lambda_identity = lambda_identity
        self.use_Grad = False  # Disabled GAN discriminator guidance

        # ── Identity Loss: ArcFace + LPIPS hybrid ────────────────────────────
        #    ArcFace (InceptionResnetV1 VGGFace2) = same model used in evaluation
        #    → training directly optimizes ArcFace Top-1 / Top-5 retrieval score
        if self.use_identity_loss:
            import lpips
            from facenet_pytorch import InceptionResnetV1
            # Lightning will automatically move these to the correct device
            self.arcface_loss = InceptionResnetV1(pretrained='vggface2').eval()
            for param in self.arcface_loss.parameters():
                param.requires_grad = False

            self.vgg_loss = lpips.LPIPS(net='vgg').eval()
            for param in self.vgg_loss.parameters():
                param.requires_grad = False

        # ── ControlNet (Realistic Vision V5 backbone) ─────────────────────────
        project_root = Path(__file__).resolve().parents[2]
        self.project_root = project_root
        self.generator = create_model(str(self.project_root / 'models' / 'cldm_v15.yaml')).cpu()
        self.generator.load_state_dict(load_state_dict(sd_file, location='cpu'), strict=False)
        self.generator.sd_locked = True
        self.generator.only_mid_control = False

        if show_params:
            g_params = self.get_parameter_number(self.generator)
            print('ControlNet parameters:', g_params)
            if self.use_identity_loss:
                arc_params = self.get_parameter_number(self.arcface_loss)
                print('ArcFace Identity Loss parameters:', arc_params)
                vgg_params = self.get_parameter_number(self.vgg_loss)
                print('LPIPS Perceptual Loss parameters:', vgg_params)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def get_parameter_number(self, net):
        total_num = sum(p.numel() for p in net.parameters())
        trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
        return {'Total': total_num, 'Trainable': trainable_num}

    def on_load_checkpoint(self, checkpoint):
        state_dict = checkpoint.get("state_dict", {})
        
        # Remove legacy discriminator and GAN keys so older checkpoints load seamlessly
        keys_to_remove = [k for k in list(state_dict.keys()) if k.startswith('discriminator.') or k.startswith('criterionGAN.')]
        for k in keys_to_remove:
            state_dict.pop(k, None)

        if not self.use_identity_loss:
            return

        for name, module in (("arcface_loss", self.arcface_loss),
                             ("vgg_loss", self.vgg_loss)):
            for key, value in module.state_dict().items():
                state_dict.setdefault(f"{name}.{key}", value)

    # ── Optimizers ────────────────────────────────────────────────────────────

    def configure_optimizers(self):
        opt_g = torch.optim.AdamW(list(self.generator.control_model.parameters()), lr=1e-5)
        return [opt_g]

    # ── Loss Helpers ─────────────────────────────────────────────────────────

    def _identity_loss(self, fake_images, real_images, views):
        """
        ArcFace + LPIPS identity/perceptual loss.
        fake_images / real_images: (B, 3, H, W) in [-1, 1] range.
        views: list of view strings (e.g., ['front', 'side', ...])
        """
        # 1. LPIPS accepts any spatial size in [-1, 1] and is applied to all
        loss_lpips = self.vgg_loss(fake_images, real_images).mean()

        # 2. ArcFace is only applied to 'front' views
        loss_arcface = torch.zeros((), device=fake_images.device)
        front_indices = [i for i, v in enumerate(views) if v == 'front']
        
        if front_indices:
            g_front = fake_images[front_indices]
            r_front = real_images[front_indices]
            
            g_arc = F.interpolate(g_front.float(), size=(160, 160),
                                  mode='bilinear', align_corners=False)
            r_arc = F.interpolate(r_front.float(), size=(160, 160),
                                  mode='bilinear', align_corners=False)
            
            g_emb = self.arcface_loss(g_arc)
            r_emb = self.arcface_loss(r_arc)
            loss_arcface = (1.0 - F.cosine_similarity(g_emb, r_emb)).mean()

        return loss_arcface + loss_lpips

    def _diffusion_losses(self, x_start, cond):
        """
        Standard diffusion epsilon loss.
        """
        t = torch.randint(0, self.generator.num_timesteps, (x_start.shape[0],),
                          device=x_start.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.generator.q_sample(x_start=x_start, t=t, noise=noise)

        model_output = self.generator.apply_model(x_noisy, t, cond)
        loss_noise_per = self.generator.get_loss(model_output, noise, mean=False).mean([1, 2, 3])
        loss_noise = loss_noise_per.mean()

        x0_pred = self.generator.predict_start_from_noise(x_noisy, t, noise=model_output)
        fake_images = torch.clamp(self.generator.decode_first_stage(x0_pred), -1.0, 1.0)

        return loss_noise, fake_images

    def _compute_generator_losses(self, batch):
        real_images = einops.rearrange(batch['jpg'], 'b h w c -> b c h w')
        views = batch.get('view', ['front'] * real_images.shape[0])

        x, c = self.generator.get_input(batch, 'jpg')
        loss_Noise, fake_images = self._diffusion_losses(x, c)

        loss_identity = torch.zeros((), device=real_images.device)
        if self.use_identity_loss:
            loss_identity = self._identity_loss(fake_images, real_images, views)

        G_loss = (
            self.lambda_noise * loss_Noise
            + self.lambda_identity * loss_identity
        )

        losses = {
            "loss_Noise": loss_Noise,
            "loss_identity": loss_identity,
            "G_loss": G_loss,
        }
        return losses, fake_images

    # ── Training Step ─────────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        self.generator.train()

        g_opt = self.optimizers()

        losses, fake_images = self._compute_generator_losses(batch)
        loss_Noise = losses["loss_Noise"]
        loss_identity = losses["loss_identity"]
        G_loss = losses["G_loss"]

        self.log('G_loss', G_loss, prog_bar=True)
        self.log('loss_Noise', loss_Noise, prog_bar=False)
        self.log('loss_identity', loss_identity, prog_bar=False)

        g_opt.zero_grad()
        self.manual_backward(G_loss)
        g_opt.step()

        self.save_json('train', float(loss_Noise), float(loss_identity), float(G_loss))

    # ── Validation Step ───────────────────────────────────────────────────────

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        self.generator.eval()

        losses, fake_images = self._compute_generator_losses(batch)
        loss_Noise = losses["loss_Noise"]
        loss_identity = losses["loss_identity"]
        G_loss = losses["G_loss"]

        self.log('val_G_loss', G_loss, prog_bar=True)
        self.log('val_loss_identity', loss_identity, prog_bar=True)

        self.save_json('valid', float(loss_Noise), float(loss_identity), float(G_loss))

    # ── Logging ───────────────────────────────────────────────────────────────

    def save_json(self, prefix, loss_Noise, loss_identity, G_loss):
        log_dir = self.project_root / 'lightning_logs' / 'image_log'
        os.makedirs(log_dir, exist_ok=True)
        data = {
            'epoch':        self.current_epoch,
            'global_step':  self.global_step,
            'loss_Noise':   loss_Noise,
            'loss_identity': loss_identity,
            'G_loss':       G_loss,
            'prefix':       prefix,
        }
        path = log_dir / f'{prefix}_loss.json'
        with open(path, 'a') as f:
            f.write(json.dumps(data) + '\n')
