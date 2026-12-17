# Ptc-Net
# Mam-Unet
This code is directly related to our manuscript submitted to the Pattern Analysis and Applications We encourage readers to cite the manuscript when using this code and welcome submissions to Pattern Analysis and Applications.


![总框架图]([https://github.com/user-attachments/assets/3c3d4935-f7c5-4400-9046-2f32cd2ffeca](https://github.com/daskdahd/Ptc-Net/commit/5abd00e7b8d179f9ff7541b56a5f9638d86fd1ca))
![总框架图](https://github.com/user-attachments/assets/3c3d4935-f7c5-4400-9046-2f32cd2ffeca)





✨ Core Features


Propose a Prompt-Aware Guidance Mechanism (PAGM). By introducing a dynamic sparse attention scheme with a Top-k selection strategy, PAGM adaptively recalibrates input features, suppressing redundant computations while enhancing salient semantic responses. This design enables efficient modeling of global dependencies in high-resolution scenarios and significantly improves the model’s robustness to noise and its semantic focusing capability in complex industrial backgrounds.

Propose a Context-Guided Fusion Mechanism (CGFM). CGFM constructs a heterogeneous dual-path architecture that captures high-frequency local details and long-range contextual dependencies, respectively. Combined with a lightweight channel gating mechanism for adaptive feature reweighting, it effectively alleviates over-smoothing and detail loss in conventional fusion strategies, thereby significantly enhancing the model’s ability to perceive small defects and ambiguous boundaries.
	
Propose a Token Statistics–Driven Transformer (TSTD). TSTD introduces a competition-based attention reweighting mechanism driven by token statistics, transforming feature updates from uniform propagation to selective enhancement. This enables more discriminative semantic reorganization during the decoding stage, thereby improving semantic consistency and structural preservation, while optimizing overall representation quality without incurring significant computational overhead.


 Environment Configuration


 
torch


torchvision

tensorboard

scipy==1.15.3

numpy==1.24.4

matplotlib==3.10.3

opencv_python==  4.11.0.86

Pillow==8.2.0

h5py==2.10.0

labelme==3.16.7

mamba_ssm  == 2.2.4



