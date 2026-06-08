# Research-Grade Methodology & Architecture Framework (Cross-View Protocol)

This document outlines the formal technical methodology, mathematical formulations, and system architecture flow for our **Identity-Preserving Craniofacial Reconstruction** framework configured with the **Cross-View Pairing Protocol**. It is formatted to align with the conventions of top-tier computer vision conferences (e.g., BMVC).

---

## 1. System Architecture Diagram

Below is the complete, publication-quality system architecture diagram of our proposed framework configured with the **Cross-View Pairing Protocol**, rendered using a professional serif academic font (Times New Roman) and containing actual subject data (frontal and lateral views of skulls, ground truth faces, and reconstructed outputs):

![System Architecture Framework](craniofacial_architecture_framework_cross.png)

*Figure 1: Overall pipeline of our proposed framework. The Cross-View Pairing Selector block routes the inputs through four pairing combinations during training/generation (Front Face - Front Skull, Front Face - Side Skull, Side Face - Side Skull, Side Face - Front Skull). The trainable ControlNet receives the 2D projected skull morphology. The frozen UNet (Realistic Vision V5.1) receives the noisy latents, text embeddings, and ControlNet features via skip-connections. The output is optimized using a joint Perceptual (LPIPS) and Biometric (ArcFace, frontal only) loss.*

---

## 2. Cross-View Pairing Protocol

To enable robust 3D-aware representations and prevent camera-viewpoint overfitting, we implement a **Cross-View Pairing Protocol** during training. 

Rather than strictly pairing matching views (e.g. Front Face to Front Skull), the data loader dynamically samples and pairs inputs in four combinations:
1. **Front Face ($F_{\text{front}}$) - Front Skull ($S_{\text{front}}$)** (Matching)
2. **Front Face ($F_{\text{front}}$) - Side Skull ($S_{\text{side}}$)** (Cross-View)
3. **Side Face ($F_{\text{side}}$) - Side Skull ($S_{\text{side}}$)** (Matching)
4. **Side Face ($F_{\text{side}}$) - Front Skull ($S_{\text{front}}$)** (Cross-View)

### **Scientific Justification:**
Cross-view pairing decouples the camera viewpoint of the target face from the 3D morphological structure of the skull. This forces the ControlNet and UNet spatial layers to map underlying anatomical correlations to identity embeddings rather than memorize 2D silhouette boundaries associated with a single camera angle.

---

## 3. Mathematical Problem Formulation

Craniofacial reconstruction is formulated as an ill-posed inverse mapping problem. Given a 2D projected skull morphology $S \in \mathbb{R}^{H \times W \times 3}$, our goal is to reconstruct a photo-realistic, identity-preserving craniofacial face surface $F \in \mathbb{R}^{H \times W \times 3}$:

$$\mathcal{M}: S \to F$$

This mapping is highly ill-posed because multiple soft-tissue variations (lip volume, adipose tissue distribution, skin tone, nose cartilage geometry) can map to the exact same bone structure $S$. Standard $L_2$ pixel-level reconstruction losses address this by averaging all possible solutions, yielding blurry, generic faces. We resolve this by framing the mapping as a **conditioned latent diffusion process**, leveraging generative priors to sample realistic facial details while locking anatomical boundaries.

---

## 4. Generative Diffusion Prior Backbone

Rather than training a visual generator from scratch, we employ **Realistic Vision V5.1** (a specialized Stable Diffusion v1.5 model fine-tuned for human face photorealism) as our generative backbone. 

Let $\mathcal{E}$ and $\mathcal{D}$ denote the encoder and decoder of a vector-quantized autoencoder. The real face target $F$ is mapped to a latent space: $z_0 = \mathcal{E}(F)$. The forward process adds Gaussian noise to the latents over $t \in [1, T]$ steps:

$$z_t = \sqrt{\bar{\alpha}_t} z_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

Our network learns a conditioned denoiser $\epsilon_\theta(z_t, t, \mathbf{c})$ that predicts the noise vector $\epsilon$ given the timestep $t$ and multi-modal conditioning vector $\mathbf{c}$.

---

## 5. ControlNet Geometric Conditioning

To enforce strict skeletal alignment, we use a **ControlNet** branch. The original UNet denoising architecture consists of downsampling blocks, a middle block, and upsampling blocks. 

* **Locked Branch:** The weights of the generative backbone's UNet are locked to preserve natural face synthesis priors.
* **Trainable Control Branch:** A duplicate of the UNet's downsampling and middle blocks accepts the skull projection $S$ (preprocessed to $[-1, 1]$) through a set of feature-matching convolution layers.
* **Zero-Convolutions:** The outputs of the control branch are passed through zero-initialized $1 \times 1$ convolutions ($Z$) and added to the skip-connections of the locked UNet:

$$y_i = \text{LockedBlock}_i(x_i) + Z_i(\text{ControlBlock}_i(x_i + S, \mathbf{c}_{\text{text}}))$$

This architecture ensures that geometric constraints from the skull jawlines, eye sockets, and cheekbones are hard-coded into the latents without degrading the generative capacity of the diffusion backbone.

---

## 6. Demographic Attribute Dropout Regularization

To prevent the model from "cheating" by memorizing demographic text labels in the prompt conditioning vector $\mathbf{c}_{\text{text}}$, we implement a **Demographic Attribute Dropout** mechanism. 

The full prompt is structured as:

$$P_{\text{full}} = \{O, \text{"neutral"}, A, G, S\}$$

Where:
* $O \in \{\text{"front-facing"}, \text{"side profile"}\}$ (Orientation)
* $A \in \{\text{"early 20s"}, \text{"mid 20s"}, \dots\}$ (Age group)
* $G \in \{\text{"male"}, \text{"female"}\}$ (Gender)
* $S \in \{\text{"lean face"}, \text{"average face"}, \text{"chubby face"}\}$ (Face shape)

During training, we apply a drop probability $p = 0.45$ specifically targeting demographic descriptors:

$$P_{\text{training}} = \begin{cases} \{O, \text{"neutral"}\} & \text{with probability } p = 0.45 \\ \{O, \text{"neutral"}, A, G, S\} & \text{with probability } 1-p = 0.55 \end{cases}$$

---

## 7. Joint Biometric-Perceptual Optimization

We optimize the trainable ControlNet parameters using a joint multi-task loss function:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{noise}} \mathcal{L}_{\text{noise}} + \lambda_{\text{identity}} \mathcal{L}_{\text{identity}}$$

Where $\lambda_{\text{noise}} = 1.0$ and $\lambda_{\text{identity}} = 0.20$.

### **1. Latent Noise Reconstruction Loss ($\mathcal{L}_{\text{noise}}$)**
Operates in the VAE latent space to align general layout and ensure stability:

$$\mathcal{L}_{\text{noise}} = \mathbb{E}_{z \sim \mathcal{E}(F), t, \epsilon \sim \mathcal{N}(0, \mathbf{I})} \left[ \| \epsilon - \epsilon_\theta(z_t, t, \mathbf{c}) \|_2^2 \right]$$

### **2. Joint Perceptual & Biometric Identity Loss ($\mathcal{L}_{\text{identity}}$)**
To calculate image-space losses, we compute a predicted reconstruction of the clean latent $z_0$:

$$\hat{z}_0 = \frac{z_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\theta(z_t, t, \mathbf{c})}{\sqrt{\bar{\alpha}_t}}$$

The decoded synthesized face is $F_{\text{synth}} = \text{clamp}(\mathcal{D}(\hat{z}_0), -1.0, 1.0)$. The identity loss is formulated as:

$$\mathcal{L}_{\text{identity}} = \mathcal{L}_{\text{LPIPS}}(F_{\text{synth}}, F_{\text{real}}) + \mathbb{I}(O = \text{"front"}) \cdot \mathcal{L}_{\text{ArcFace}}(F_{\text{synth}}, F_{\text{real}})$$

* **$\mathcal{L}_{\text{LPIPS}}$ (Perceptual Align):** Extracted using a frozen VGG backbone to ensure natural texture, shading, and local spatial consistency:
  $$\mathcal{L}_{\text{LPIPS}} = \sum_l \frac{1}{H_l W_l} \sum_{h,w} \| w_l \odot (\phi^l(F_{\text{synth}})_{h,w} - \phi^l(F_{\text{real}})_{h,w}) \|_2^2$$
* **$\mathcal{L}_{\text{ArcFace}}$ (Biometric Preserv):** Extracted using an InceptionResnetV1 network pretrained on VGGFace2 ($\Phi$). Since biometric verification models are inherently biased towards frontal viewpoints, we restrict this loss to frontal-facing inputs ($\mathbb{I}(O = \text{"front"})$) to prevent noisy gradients from lateral profiles:
  $$\mathcal{L}_{\text{ArcFace}} = 1.0 - \frac{\Phi(F_{\text{synth}}) \cdot \Phi(F_{\text{real}})}{\|\Phi(F_{\text{synth}})\|_2 \|\Phi(F_{\text{real}})\|_2}$$

---

## 8. Comparative Framework Table (BMVC Ready)

The following table summarizes the core differences between our framework and state-of-the-art craniofacial reconstruction models:

| Dimension | Standard GAN Methods | ICCR Baseline (mqzhang2024) | **Our Enhanced Pipeline (Ours)** |
| :--- | :--- | :--- | :--- |
| **Generative Backbone** | GAN / Autoencoder | Stable Diffusion v1.5 | **Realistic Vision V5.1 (Facial Prior)** |
| **Geometry Constraints** | 3DMM / Dense Land. | ControlNet + PiPNet Land. | **ControlNet 2D Skull Projection Maps** |
| **Training Alignment** | Single-view only | Single-view pairing (1-to-1) | **Cross-View Pairing (F-F, F-L, L-L, L-F)** |
| **Optimization Target** | $L_1$ / $L_2$ pixel loss | Noise + Land. + Discrim. FM | **Noise + Perceptual (LPIPS) + Identity (ArcFace)** |
| **Frontal Alignment** | Average Face Blurring | Loose coordinate mapping | **ArcFace Cosine Embedding Optimization** |
| **Text Prompting** | N/A (No text condition) | Standard prompt dropout (50%) | **45% Demographic Attribute Dropout** |
| **Reconstruction Fidelity** | Blurry, low detail | Moderate realism | **Photo-realistic textures, skin, and shadows** |
