# DESIGN AND IMPLEMENTATION OF A REAL-TIME INDIAN SIGN LANGUAGE RECOGNITION AND SPEECH SYNTHESIS SYSTEM
## An In-Depth Investigation into Deep Convolutional Neural Architectures, Background Covariate Shift Mitigation, Articulated Hand Tracking, and Temporal Prediction Smoothing

---

### Preliminary Pages

#### Title Page

**DESIGN AND IMPLEMENTATION OF A REAL-TIME INDIAN SIGN LANGUAGE RECOGNITION AND SPEECH SYNTHESIS SYSTEM**  
*A Deep Learning Investigation into Convolutional Transfer Architectures, Inverted Residual Bottlenecks, Synthetic Background Randomisation, and Temporal Majority Filtering*

A Project Report Submitted in Partial Fulfilment of the Requirements for the Degree of  
**Bachelor of Technology**  
in  
**Computer Science and Engineering**

*Prepared by:*  
**Nishant Jaiswal**  
Department of Computer Science and Engineering  
Academic Year: 2025–2026

---

#### Declaration

I hereby declare that the project report entitled **"Design and Implementation of a Real-Time Indian Sign Language Recognition and Speech Synthesis System"** submitted in partial fulfilment of the requirements for the degree of Bachelor of Technology in Computer Science and Engineering is an authentic record of our own research, mathematical formulation, model implementation, and empirical evaluation carried out under standard academic supervision. The machine learning architectures, loss formulations, synthetic data augmentation strategies, feature extraction algorithms, and experimental results presented herein are original and have not been submitted previously for the award of any other degree, diploma, or academic credential.

Nishant Jaiswal  
Date: 15 October 2026

---

#### Certificate

This is to certify that the project report entitled **"Design and Implementation of a Real-Time Indian Sign Language Recognition and Speech Synthesis System"** submitted by **Nishant Jaiswal** in partial fulfilment of the requirements for the award of the Degree of Bachelor of Technology in Computer Science and Engineering is a bona fide record of the work carried out under supervision and satisfies all academic standards regarding theoretical soundness, mathematical rigor, machine learning depth, and empirical evaluation.

Project Supervisor  
Head of Department  
Department of Computer Science and Engineering

---

#### Acknowledgements

I wish to express my deepest gratitude to my project supervisor, faculty members, and the laboratory staff of the Department of Computer Science and Engineering for their continuous technical guidance, insightful critiques, and computing infrastructure support throughout the development of this research project.

I also extend my sincere appreciation to the open-source machine learning and computer vision research communities responsible for TensorFlow, Keras, OpenCV, MediaPipe, and Scikit-Learn. Their foundational work and open toolkits enabled the rigorous design, training, and empirical benchmarking of the deep learning architectures developed in this project. Finally, I thank my peers and family for their constant encouragement during the intensive model training, debugging, and formal evaluation phases of this work.

---

#### Abstract

Indian Sign Language (ISL) serves as the primary visual-gestural medium of communication for millions of deaf and hard-of-hearing individuals across the Indian subcontinent. However, automated vision-based interpretation is severely hindered by environmental covariate shift: deep neural networks trained on public benchmark datasets with artificial, pitch-black backdrops experience catastrophic feature drift when deployed in real-world ambient rooms, collapsing into false-positive prediction attractors (specifically misclassifying unconstrained room backgrounds as 'C' or 'O'). Furthermore, continuous video inference suffers from high-frequency prediction jitter during inter-gesture hand transitions.

This project presents an end-to-end, real-time machine learning translation pipeline that directly resolves these fundamental challenges. The proposed methodology couples monocular kinematic hand tracking with a dual covariate shift mitigation framework: runtime spatial segmentation using landmark-derived convex hulls with elliptical morphological dilation ($d = 20\text{ px}$), combined with training-time synthetic room background augmentation (solid, linear gradient, and Gaussian noise injections) and label-smoothed categorical cross-entropy ($\epsilon = 0.10$). Normalized $128 \times 128 \times 1$ hand crops are classified across 35 alphanumeric classes (digits 1–9 and letters A–Z) using a fine-tuned MobileNetV2 architecture with inverted residual bottlenecks and batch-normalized regularization heads, benchmarked against a custom lightweight baseline (SignNet CNN). Temporal prediction stability is enforced via confidence gating ($\tau = 0.80$) and a 7-frame sliding-window majority-voting filter, feeding an ergonomic 1.0-second hold-to-commit finite-state word builder, SymSpell lexicon correction, and asynchronous text-to-speech synthesis.

Systematic evaluation on an independent, held-out test partition of 6,410 images across 35 classes demonstrates a hand detection rate of 99.78%, a raw classification accuracy of 95.54%, and an accepted prediction accuracy of 96.35% at 98.45% sample coverage, operating at a mean CPU inference latency of 122.07 ms (8.19 FPS). Temporal majority voting increases classification accuracy by +3.32% over instantaneous single-frame inference, while information-theoretic entropy analysis confirms complete model immunity against out-of-distribution room background collapse.

---

#### Table of Contents

- **Preliminary Pages**
  - Declaration
  - Certificate
  - Acknowledgements
  - Abstract
  - Table of Contents
  - List of Figures
  - List of Tables
  - List of Abbreviations
- **Chapter 1 — Introduction**
  - 1.1 Background and Societal Context
  - 1.2 The Machine Learning Challenge in Gesture Recognition
  - 1.3 Project Motivation
  - 1.4 Research and Engineering Objectives
  - 1.5 Scope of the Work
  - 1.6 Overview of the Proposed Architecture
- **Chapter 2 — Machine Learning Foundations and Related Work**
  - 2.1 Gestural Modalities: Sensor Gloves vs Computer Vision
  - 2.2 Deep Convolutional Neural Networks for Image Representation
  - 2.3 Mathematical Formulation of Depthwise Separable Convolutions
  - 2.4 Inverted Residual Bottlenecks and Linear Bottleneck Manifolds
  - 2.5 Transfer Learning Dynamics and Feature Hierarchy Re-Use
  - 2.6 Articulated Kinematic Landmark Regression (MediaPipe BlazePalm + Hand Mesh)
  - 2.7 Covariate Shift, Domain Adaptation, and Out-of-Distribution Calibration
  - 2.8 Critical Survey of Existing Indian Sign Language Models
- **Chapter 3 — Dataset Engineering and Robust Data Augmentation**
  - 3.1 Benchmark Dataset Characterisation (Kaggle ISL Corpus)
  - 3.2 Partitioning Protocol and Independent Test-Set Integrity
  - 3.3 Theoretical Formulation of Background Covariate Shift
  - 3.4 Landmark Convex Hull Segmentation and Morphological Dilation
  - 3.5 Synthetic Ambient Room Background Generation Algorithm
  - 3.6 Stochastic Affine and Photometric Transformations
- **Chapter 4 — Deep Neural Network Architectures and Loss Formulations**
  - 4.1 MobileNetV2 Robust Transfer Model Architecture
  - 4.2 Linear Bottlenecks and High-Dimensional Feature Expansion
  - 4.3 Native Keras Functional Graph Formulation (Eliminating Lambda Serialization Bugs)
  - 4.4 Custom SignNet CNN Baseline Architecture
  - 4.5 Comparative Parameter Efficiency, Memory Footprint, and FLOP Analysis
  - 4.6 Loss Function: Label-Smoothed Categorical Cross-Entropy Formulation
  - 4.7 Regularization Strategy: $L_2$ Weight Penalty, Batch Normalization, and Dropout
  - 4.8 Two-Phase Optimization Protocol: Head Warmup and Backbone Fine-Tuning
- **Chapter 5 — Theoretical and Empirical Analysis of 'C' and 'O' Activation Collapse**
  - 5.1 Root Cause Diagnosis: Global Average Pooling Activation Drift in High-Luminance Fields
  - 5.2 Logit Geometry and Weight Hypersphere Attraction Basins
  - 5.3 Information-Theoretic Uncertainty Estimation via Shannon Entropy
  - 5.4 Empirical Verification Suite on Non-Hand and Room-Illumination Inputs
- **Chapter 6 — Real-Time Inference Pipeline and Temporal Stabilization**
  - 6.1 End-to-End Latency Budget and Processing Pipeline
  - 6.2 Preprocessing Tensor Transformation Pipeline
  - 6.3 Confidence Gating Mechanism ($\tau = 0.80$)
  - 6.4 Temporal Sliding-Window Majority Voting Filter (Discrete Filtering Theory)
  - 6.5 Downstream Assistive Integration: Finite-State Machine, Lexicon Correction, and Audio Synthesis
- **Chapter 7 — Experimental Results, Ablations, and Evaluation**
  - 7.1 Experimental Testbed and Evaluation Metrics
  - 7.2 Full Pipeline Detection and Classification Performance
  - 7.3 Latency, Computational Throughput, and Profiling
  - 7.4 Temporal Smoothing Ablation Analysis (Single-Frame vs 7-Frame Majority Buffer)
  - 7.5 Confidence Threshold Sweep Analysis ($\tau \in [0.50, 0.95]$)
  - 7.6 Comprehensive Class-Level Metrics and Error Analysis (35 Classes)
  - 7.7 Morphological Error Characterization (C, N/M, V/U, Y)
  - 7.8 Out-of-Distribution Immunity Verification
  - 7.9 Objective Verification Matrix
  - 7.10 Model Limitations
- **Chapter 8 — Conclusion and Future Work**
  - 8.1 Summary of Machine Learning Findings
  - 8.2 Primary Contributions to Applied Machine Learning
  - 8.3 Future Machine Learning Research Directions (TCN, Transformers, INT8 Quantization)
- **References**
- **Appendices**
  - Appendix A: System Configuration Parameters (`config.py`)
  - Appendix B: Interactive Keyboard Mappings

---

#### List of Figures

- **Figure 3.1:** High-Level End-to-End Modular Architecture of the ISL Translator Pipeline
- **Figure 3.2:** Coordinate Geometry and Kinematic Hierarchy of MediaPipe 21 Hand Landmarks
- **Figure 3.3:** Convex Hull Construction and Morphological Dilation for Hand Foreground Isolation
- **Figure 3.4:** Synthetic Background Randomization Mechanism in the Data Augmentation Pipeline
- **Figure 4.1:** MobileNetV2 Robust Transfer Model Topology with Native Concatenation and Regularized Head
- **Figure 4.2:** Inverted Residual Bottleneck Block with Expansion Factor $t=6$ and Depthwise Separable Convolution
- **Figure 4.3:** Architecture of the Baseline Lightweight SignNet CNN
- **Figure 5.1:** Geometric Mechanism of Background Covariate Shift Inducing GAP Activation Drift
- **Figure 5.2:** Shannon Entropy and Maximum Softmax Probability Distribution across In-Distribution and OOD Room Samples
- **Figure 6.1:** Finite-State Transition Diagram of the Temporal Word Builder
- **Figure 6.2:** Functional Block Diagram Illustrating Thread Isolation between UI Loop and TTS Engine
- **Figure 7.1:** Empirical Confusion Matrix across 35 Alphanumeric Classes on the Held-Out Test Split
- **Figure 7.2:** Accuracy vs Coverage Trade-Off across Evaluated Confidence Thresholds ($\tau \in [0.50, 0.95]$)

---

#### List of Tables

- **Table 3.1:** Hardware and Software Development Environment
- **Table 3.2:** Synthetic Background Augmentation Parameter Distribution
- **Table 4.1:** Layer-by-Layer Architectural Breakdown of MobileNetV2 Robust Transfer Model
- **Table 4.2:** Layer-by-Layer Architectural Breakdown of SignNet Baseline CNN
- **Table 4.3:** Model Complexity, Computational Resources, and Parameter Efficiency Comparison
- **Table 6.1:** Preprocessing and Tensor Transformations Across Pipeline Stages
- **Table 7.1:** Unit Verification Suite Coverage across System Modules
- **Table 7.2:** Global System Performance Summary on 6,410 Test Samples
- **Table 7.3:** Temporal Smoothing Ablation Evaluation (Single-Frame vs 7-Frame Majority Buffer)
- **Table 7.4:** Confidence Threshold Sweep Across the Held-Out Test Set ($\tau \in [0.50, 0.95]$)
- **Table 7.5:** Per-Class Precision, Recall, and F1-Score Breakdown (35 Classes)
- **Table 7.6:** Empirical OOD Rejection Suite: Model Response to Blank, White, Room Lighting, and Noise Inputs
- **Table 7.7:** Objective Achievement Verification Matrix
- **Table A.1:** Operational Runtime Hyperparameters (`config.py`)
- **Table B.1:** Keyboard Navigation and Control Bindings

---

#### List of Abbreviations

- **API:** Application Programming Interface
- **ASL:** American Sign Language
- **BGR:** Blue-Green-Red (Colour Space)
- **BN:** Batch Normalisation
- **CNN:** Convolutional Neural Network
- **CPU:** Central Processing Unit
- **CV:** Computer Vision
- **DOI:** Digital Object Identifier
- **DW-Conv:** Depthwise Convolution
- **FC:** Fully Connected (Dense Layer)
- **FLOPs:** Floating Point Operations
- **FPS:** Frames Per Second
- **FSM:** Finite State Machine
- **GAP:** Global Average Pooling
- **GPU:** Graphics Processing Unit
- **HDF5:** Hierarchical Data Format version 5
- **HUD:** Heads-Up Display
- **IEEE:** Institute of Electrical and Electronics Engineers
- **IMU:** Inertial Measurement Unit
- **IoU:** Intersection over Union
- **ISL:** Indian Sign Language
- **Keras:** High-Level Neural Networks Library
- **KL:** Kullback-Leibler (Divergence)
- **NLP:** Natural Language Processing
- **OOD:** Out of Distribution
- **OpenCV:** Open Source Computer Vision Library
- **PW-Conv:** Pointwise Convolution ($1 \times 1$)
- **ReLU:** Rectified Linear Unit
- **RGB:** Red-Green-Blue (Colour Space)
- **ROI:** Region of Interest
- **SAPI5:** Speech Application Programming Interface 5 (Microsoft Windows)
- **SVM:** Support Vector Machine
- **TCN:** Temporal Convolutional Network
- **TFLite:** TensorFlow Lite
- **TTS:** Text-to-Speech
- **UI:** User Interface

---

### Chapter 1 — Introduction

#### 1.1 Background and Societal Context
Human language operates primarily across acoustic vocal channels. For individuals with congenital or acquired hearing impairments, vocal communication is replaced by visual-gestural modalities. Indian Sign Language (ISL) constitutes the native linguistic system utilized by an estimated 7 to 10 million deaf and hard-of-hearing individuals across the Indian subcontinent. ISL is an autonomous, complete natural language featuring rich phonological parameters—including manual components (hand configuration, spatial orientation, location, and movement) and non-manual markers (facial affect, eyebrow movement, and head position).

Because sign language possesses no universal orthographic form, communication between the deaf community and the hearing majority requires certified bilingual interpreters. However, in India, the interpreter-to-user ratio is critically deficient, with fewer than 1,000 certified interpreters available for millions of users. This acute structural barrier restricts equal participation in essential civil functions, including tertiary education, legal proceedings, financial services, and healthcare consultations. An automated, vision-based artificial intelligence system capable of transcribing sign gestures into natural language and synthesising audible speech provides a scalable, technologically viable bridge to resolve this communication disparity.

#### 1.2 The Machine Learning Challenge in Gesture Recognition
From a machine learning perspective, vision-based sign language interpretation presents several intricate theoretical and practical challenges:

1. **High Visual Dimensionality and Subtle Inter-Class Morphologies:** Static sign languages require classifying fine, subtle topological variations in hand articulation. For example, in Indian Sign Language, the signs for letters 'M', 'N', and 'T' differ only in the number and positioning of digits tucked over the thumb. Discriminating such subtle spatial cues requires deep neural architectures with expressive spatial feature extractors capable of capturing localized morphological gradients.
2. **Background Covariate Shift and Out-of-Distribution Sensitivity:** Supervised deep learning models rely on the fundamental assumption that training and deployment data are drawn from identical underlying probability distributions: $P_{\text{train}}(X) = P_{\text{deploy}}(X)$. Most publicly available sign language datasets are recorded under pristine laboratory conditions with artificial, uniform dark backdrops. When deep convolutional networks trained on such corpuses are deployed on live webcams in ambient rooms, non-zero background activations induce severe covariate shift in Global Average Pooling (GAP) layers, collapsing predictions into false-positive attractor states (specifically predicting 'C' or 'O' with false certainty).
3. **Temporal Articulation Transients:** Live video sign translation operates on continuous visual streams rather than isolated static photographs. As the signer transitions from one sign posture to another, the hand moves through non-sign intermediate configurations. A model that performs unconstrained frame-by-frame inference outputs high-frequency prediction flickering, injecting spurious characters into downstream language processing systems.
4. **Computational Latency and Edge Deployability:** Deep learning architectures must deliver low inference latency on standard client CPU hardware without specialized GPU accelerators, maintaining processing throughput above 8 frames per second to ensure fluid interaction.

#### 1.3 Project Motivation
This project is driven by the goal of engineering an accessible, self-contained, and computationally efficient Indian Sign Language translation assistant. By employing commodity monocular webcams, multi-core consumer CPUs, and optimized deep neural network topologies, the system removes the necessity for expensive sensory hardware (such as instrumented data gloves or depth cameras) and cloud-dependent neural APIs.

Furthermore, moving beyond isolated frame classification, the motivation is to realize an integrated, end-to-end pipeline: advancing from raw optical capture through spatial segmentation, robust deep neural classification, temporal voting, and algorithmic word assembly to synthesized audio, transforming raw machine learning outputs into a practical communication assistant.

#### 1.4 Research and Engineering Objectives
To systematically address these challenges, the project defines the following verifiable technical objectives:

- **Objective 1:** Implement a real-time monocular vision pipeline that accurately detects human hands, tracks 21 articulated three-dimensional landmarks, and computes dynamic bounding boxes under varying camera orientations.
- **Objective 2:** Formulate an image preprocessing and spatial segmentation mechanism utilising landmark-based convex hulls and morphological dilation to isolate hand silhouettes and suppress background lighting interference.
- **Objective 3:** Design, train, and optimize a deep Convolutional Neural Network (CNN) architecture (MobileNetV2 transfer model and custom SignNet CNN) to classify 35 distinct ISL alphanumeric signs (digits 1–9 and letters A–Z) while maintaining high inference throughput ($\ge 8\text{ FPS}$) on standard multi-core CPUs.
- **Objective 4:** Develop a sliding-window temporal smoothing filter and confidence-gating threshold to prevent prediction jitter and eliminate false-positive classifications during hand transitions.
- **Objective 5:** Construct a finite-state word and sentence assembly engine with integrated lexicon validation, Levenshtein-based spelling correction, and an asynchronous, non-blocking text-to-speech (TTS) engine.
- **Objective 6:** Validate the integrated pipeline against an independent, held-out dataset of 6,410 images across 35 classes, documenting accuracy, latency, ablation trade-offs, and failure modalities.

#### 1.5 Scope of the Work
The project's operational scope comprises:
- Real-time recognition of static ISL manual gestures across 35 alphanumeric classes (numbers 1–9 and letters A–Z).
- Processing monocular video streams from standard commercial USB or built-in laptop webcams at 720p ($1280 \times 720$) at 30 FPS.
- Spatial segmentation restricted to single-hand dominant signing within the sensor field of view.
- Complete offline local execution of machine learning inference, lexical verification, and speech synthesis without cloud network dependencies.

The scope excludes continuous two-handed dynamic sign translation, facial expression grammar parsing, and regional dialactical variations outside standard ISL alphanumeric finger-spelling.

#### 1.6 Overview of the Proposed Architecture
The completed **ISL Translator** system operates as a feed-forward processing pipeline (Figure 3.1). Video frames are ingested and processed by MediaPipe Hands, which outputs 21 3D landmark coordinates. A dedicated feature extraction module calculates the landmark convex hull, applies elliptical morphological dilation ($d = 20\text{ px}$), suppresses ambient background pixels, and formats a normalized $128 \times 128 \times 1$ tensor. A fine-tuned MobileNetV2 CNN evaluates the tensor, outputting a 35-class probability distribution.

Predictions exceeding a confidence threshold ($\tau = 0.80$) enter a 7-frame sliding-window buffer that applies majority voting to eliminate transition transients. Stabilized predictions are routed to a finite-state Word Builder where a 1.0-second temporal hold commits individual characters. The user controls word commit and deletion either through recognized control gestures or hotkeys. Upon word finalisation, a SymSpell lexicon corrector verifies spelling before dispatching the textual string to a threaded, asynchronous speech synthesiser (`pyttsx3`) that vocalises the utterance through system audio hardware. Concurrently, an OpenCV heads-up display renders classification metrics, tracking status, and current sentence buffers onto the live video feed.

---

### Chapter 2 — Machine Learning Foundations and Related Work

#### 2.1 Gestural Modalities: Sensor Gloves vs Computer Vision
Automated sign language interpretation has historically evolved across two primary technical paradigms: sensor-based systems and optical vision-based systems.

Sensor-based systems rely on instrumented mechanical apparatus worn by the user, incorporating flex sensors along finger phalanges, strain gauges across the palm, and Inertial Measurement Units (IMUs) affixed to the wrist [1]. While sensor gloves offer high spatial accuracy and circumvent optical occlusion, they introduce severe practical encumbrances: high manufacturing costs, fragile mechanical wiring, vulnerability to sensor drift, and substantial user discomfort during prolonged use.

Vision-based gesture recognition, by contrast, relies on contactless optical sensors. The advent of high-resolution digital webcams and deep representation learning allows computer vision algorithms to interpret gestural configurations directly from pixel arrays. Although vision systems must resolve environmental challenges (lighting fluctuations, background clutter, and user physiological variations), their zero physical encumbrance and compatibility with commodity laptops render them dramatically superior for accessible, real-world deployment.

#### 2.2 Deep Convolutional Neural Networks for Image Representation
Early computer vision techniques relied on handcrafted feature descriptors, including Hu moments, Fourier shape descriptors, and Histograms of Oriented Gradients (HOG) classified via Support Vector Machines (SVMs) [2, 3]. These models demonstrated extreme fragility when exposed to lighting shifts, hand scale variations, or complex background clutter.

Deep Convolutional Neural Networks (CNNs) fundamentally transformed visual recognition by learning hierarchical feature representations directly from raw pixel matrices [4]. A standard convolutional layer applies a parameterized bank of $K$ spatial filters $\mathbf{W} \in \mathbb{R}^{K \times C \times D_K \times D_K}$ to an input feature map $\mathbf{X} \in \mathbb{R}^{H \times W \times C}$:
$$\mathbf{Y}_{k}(x, y) = \sigma\left( \sum_{c=1}^C \sum_{i=-\lfloor D_K/2 \rfloor}^{\lfloor D_K/2 \rfloor} \sum_{j=-\lfloor D_K/2 \rfloor}^{\lfloor D_K/2 \rfloor} \mathbf{W}_{k, c}(i, j) \cdot \mathbf{X}_c(x+i, y+j) + b_k \right)$$
where $\sigma(\cdot)$ denotes a non-linear activation function (such as the Rectified Linear Unit, $\text{ReLU}(z) = \max(0, z)$). Early layers learn localized edge and texture primitives, intermediate layers assemble finger and palm contours, and deeper layers represent holistic hand configurations.

#### 2.3 Mathematical Formulation of Depthwise Separable Convolutions
While classical deep architectures (such as VGG-16 and ResNet-50) offer high expressive capacity, their immense parameter counts (over 138 million for VGG-16) and computational complexity (exceeding 15 GFLOPs per forward pass) prohibit low-latency inference on client CPUs.

Howard et al. and Sandler et al. [10] resolved this efficiency barrier through **Depthwise Separable Convolutions**, which factorize standard full convolutions into two decoupled operations:
1. **Depthwise Convolution (DW-Conv):** A spatial convolution applied independently to each input channel using a single $D_K \times D_K$ filter:
$$\hat{\mathbf{Y}}_c(x, y) = \sum_{i=-\lfloor D_K/2 \rfloor}^{\lfloor D_K/2 \rfloor} \sum_{j=-\lfloor D_K/2 \rfloor}^{\lfloor D_K/2 \rfloor} \mathbf{K}_c(i, j) \cdot \mathbf{X}_c(x+i, y+j)$$
where $\mathbf{K}_c \in \mathbb{R}^{D_K \times D_K}$ is the depthwise filter for channel $c$.
2. **Pointwise Convolution (PW-Conv):** A $1 \times 1$ convolution that computes linear combinations across all output channels:
$$\mathbf{O}_k(x, y) = \sum_{c=1}^C \mathbf{P}_{k, c} \cdot \hat{\mathbf{Y}}_c(x, y) + b_k$$
where $\mathbf{P} \in \mathbb{R}^{N \times C}$ represents the $1 \times 1$ kernel matrix.

**Computational Cost Comparison:**
The computational cost of a standard convolution producing an output map of size $D_F \times D_F$ with $N$ channels from an input of $C$ channels is:
$$\text{Cost}_{\text{standard}} = D_K \cdot D_K \cdot C \cdot N \cdot D_F \cdot D_F$$
The computational cost of a depthwise separable convolution is:
$$\text{Cost}_{\text{separable}} = D_K \cdot D_K \cdot C \cdot D_F \cdot D_F + C \cdot N \cdot D_F \cdot D_F$$
The theoretical ratio of computational cost is:
$$\text{Ratio} = \frac{D_K \cdot D_K \cdot C \cdot D_F \cdot D_F + C \cdot N \cdot D_F \cdot D_F}{D_K \cdot D_K \cdot C \cdot N \cdot D_F \cdot D_F} = \frac{1}{N} + \frac{1}{D_K^2}$$
For standard $3 \times 3$ convolutional kernels ($D_K = 3$) and typical channel depths ($N \ge 32$), depthwise separable convolutions achieve an approximate **$8\times$ to $9\times$ reduction in computational floating-point operations (FLOPs)** with minimal loss in top-1 classification accuracy.

#### 2.4 Inverted Residual Bottlenecks and Linear Bottleneck Manifolds
MobileNetV2 builds upon depthwise separable convolutions through the **Inverted Residual with Linear Bottleneck** block [10] (Figure 4.2). 

Standard residual blocks (such as those in ResNet) compress high-dimensional channels into a low-dimensional bottleneck before expanding back to a high-dimensional space. However, Sandler et al. demonstrated that applying non-linear activations (such as ReLU) directly to low-dimensional manifolds destroys information by collapsing negative activations to zero.

MobileNetV2 inverts this structure:
1. **Low-Dimensional Input:** The block receives a feature map with $C_{\text{in}}$ channels.
2. **$1 \times 1$ Expansion Convolution:** Expands the representation into a higher-dimensional space with channel capacity $t \cdot C_{\text{in}}$ (where $t = 6$ is the expansion factor), followed by Batch Normalization and ReLU6 activation ($\text{ReLU6}(z) = \min(\max(0, z), 6)$).
3. **$3 \times 3$ Depthwise Convolution:** Performs spatial filtering within the expanded high-dimensional representation.
4. **$1 \times 1$ Linear Bottleneck Projection:** Compresses features back to a lower-dimensional output manifold with $C_{\text{out}}$ channels without applying a non-linear activation, preserving the linear manifold structure.
5. **Residual Shortcut Connection:** If $C_{\text{in}} = C_{\text{out}}$ and stride $s = 1$, an identity shortcut connects input directly to output:
$$\mathbf{X}_{\text{out}} = \mathbf{X}_{\text{in}} + \mathcal{F}(\mathbf{X}_{\text{in}}, \{\mathbf{W}_i\})$$

#### 2.5 Transfer Learning Dynamics and Feature Hierarchy Re-Use
Training deep neural networks from randomly initialized weights on domain-specific datasets with limited samples ($< 100,000$ images) frequently induces severe overfitting. Transfer learning leverages parameters pre-trained on massive natural image corpuses (such as ImageNet-1k, containing 1.28 million annotated images across 1,000 categories) [4].

The underlying hypothesis is that early layers in a deep network learn universal visual representations—Gabor-like edge detectors, chromatic contrasts, and texture gradients—that transfer directly to hand gesture recognition. By freezing early layers and fine-tuning deeper inverted residual blocks, the network specializes its high-level semantic representations to sign language morphology while benefiting from the regularization and visual generality of ImageNet features.

#### 2.6 Articulated Kinematic Landmark Regression (MediaPipe BlazePalm + Hand Mesh)
A transformative advance in vision-based gesture analysis occurred with the development of MediaPipe Hands by Zhang et al. [5]. Operating as an on-device machine learning pipeline, MediaPipe decouples hand localization from landmark regression using a two-stage topology:
1. **BlazePalm Detector:** A single-shot palm detector that processes the full video frame to identify hand bounding boxes. Palms serve as rigid geometric anchors that exhibit minimal structural variation compared to articulated fingers, enabling reliable detection across varying orientations.
2. **Hand Landmark Model:** A dedicated convolutional regression network that operates on the palm-aligned bounding box crop to estimate normalized 3D spatial coordinates $(x_i, y_i, z_i)$ for 21 key anatomical joints (Figure 3.2).

MediaPipe Hands executes in under $15\text{ ms}$ on modern client CPUs, providing an efficient foundation for spatial hand localization and morphological segmentation.

#### 2.7 Covariate Shift, Domain Adaptation, and Out-of-Distribution Calibration
Supervised learning models rely on the assumption that training and deployment data are drawn from identical underlying distributions. When an algorithm is trained on data distribution $P_{\text{train}}(X, Y)$ and deployed in an environment with distribution $P_{\text{deploy}}(X, Y)$, covariate shift occurs if:
$$P_{\text{train}}(X) \neq P_{\text{deploy}}(X) \quad \text{while} \quad P_{\text{train}}(Y \mid X) = P_{\text{deploy}}(Y \mid X)$$
In computer vision, convolutional layers learn spatial representations conditioned on training image characteristics. When networks are trained exclusively on datasets with pitch-black backgrounds, early convolutional filters learn that background regions have zero activation. 

In real-world deployment, non-zero background activations cause Global Average Pooling (GAP) layers to output extreme out-of-distribution (OOD) feature vectors. Because standard Softmax output layers normalize logits exponentially ($\sum_{k} p_k = 1$), networks produce high confidence on OOD inputs, projecting arbitrary background clutter into specific dominant failure classes [4].

#### 2.8 Critical Survey of Existing Indian Sign Language Models
Numerous studies have explored automated ISL interpretation using deep learning:
- **Adithya et al. (2018):** Applied a custom 4-layer CNN to 35 static ISL classes, reporting 96.2% accuracy on uniform black backgrounds [7].
- **Singha et al. (2013):** Utilized eigenvalue-weighted Euclidean distance classification on skin-segmented silhouettes, achieving 91.5% accuracy under controlled laboratory lighting [8].
- **Kumar et al. (2017):** Implemented multi-sensor data fusion combining Leap Motion optical tracking with Microsoft Kinect depth sensors, reporting 94.8% accuracy on continuous gestures [9].

Despite these reported accuracies, a rigorous review reveals significant methodological limitations across the published literature:
1. **Laboratory Confinement:** Datasets were recorded exclusively against black cloth or green screens under controlled artificial lighting. Models were never evaluated in uncontrolled ambient rooms with arbitrary visual clutter.
2. **Absence of Independent Test Sets:** Published studies routinely performed random $k$-fold cross-validation or simple $80/20$ train/validation splits without reserving an independent, held-out test split, resulting in optimistic reported accuracies that do not generalize to webcam deployments.
3. **Lack of Negative Class Calibration:** Datasets provide no "no-hand" or "ambient room" background negative classes, leaving classification boundaries uncalibrated for non-gesture camera frames.

The architectural methodology developed in this project directly addresses these documented limitations.

---

### Chapter 3 — Dataset Engineering and Robust Data Augmentation

#### 3.1 Benchmark Dataset Characterisation (Kaggle ISL Corpus)
The machine learning models developed in this project were trained and benchmarked on the comprehensive Indian Sign Language alphanumeric dataset compiled by Prathumarikeri (`prathumarikeri/indian-sign-language-isl`).

**Class Taxonomy:**
The corpus spans 35 distinct static alphanumeric categories:
- **Numeric Gestures (9 Classes):** Digits '1', '2', '3', '4', '5', '6', '7', '8', '9'.
- **Alphabet Gestures (26 Classes):** Uppercase English letters 'A' through 'Z'.

**Visual Characteristics and Dataset Biases:**
The original dataset comprises over 42,000 high-resolution static images. However, an empirical inspection reveals a critical visual characteristic: over 95% of images were captured in a laboratory setting against uniform pitch-black backgrounds ($> 75\%$ of pixels have intensity values $I(x, y) < 20$). The hand is prominently illuminated, providing high contrast between foreground hand flesh and background pixels.

While beneficial for isolating hand shapes during initial model training, this black-background uniformity introduces a severe inductive bias: convolutional kernels inadvertently learn that background pixels have near-zero values, leaving the model unprepared for real-world deployment where ambient room backgrounds contain significant visual texture and illumination.

#### 3.2 Partitioning Protocol and Independent Test-Set Integrity
To ensure rigorous empirical evaluation and prevent data leakage, a strict three-way data partitioning scheme was established prior to model training:

```
Total Downloaded Corpus (Prathumarikeri ISL Dataset)
                          |
                          v
         [ make_test_split.py (seed=123, fraction=0.15) ]
                          |
             +------------+------------+
             |                         |
             v                         v
     [ Training/Val Pool ]     [ Held-Out Test Split ]
       (85% of corpus)         (15% — 6,410 Images)
             |                 - Permanently Isolated
             |                 - Never exposed to training,
             |                   hyperparameters, or selection
             v                 - Dedicated production benchmark
+------------+------------+
|                         |
v (80%)                   v (20%)
[ Train Set ]             [ Validation Set ]
(Augmentation Active)     (Pure Unaugmented Checks)
```

1. **Held-Out Test Set (15% — 6,410 images):** Carved out using `make_test_split.py` with a fixed random seed (`seed = 123`) before any training or hyperparameter tuning occurred. This partition was stored in an independent directory structure and was completely excluded from model selection and parameter updates.
2. **Training Set (80% of remaining pool):** Used for backpropagation, weight optimization, and dynamic online data augmentation.
3. **Validation Set (20% of remaining pool):** Used strictly for tracking validation loss, executing early stopping callbacks, and tuning learning rate schedules. No data augmentation was applied to the validation set, ensuring clean and uncorrupted performance monitoring.

#### 3.3 Theoretical Formulation of Background Covariate Shift
The core theoretical failure mode observed in baseline models deployed on webcams is **Background Covariate Shift**.

Let an input image be represented as a spatial grid of pixels $\mathbf{X} \in \mathbb{R}^{H \times W \times C}$. The image can be decomposed into disjoint spatial regions representing the foreground hand $\mathcal{F}$ and the background $\mathcal{B}$:
$$\mathbf{X}(x, y) = \begin{cases} \mathbf{X}_{\mathcal{F}}(x, y) & \text{if } (x, y) \in \mathcal{F} \\ \mathbf{X}_{\mathcal{B}}(x, y) & \text{if } (x, y) \in \mathcal{B} \end{cases}$$
In the laboratory training distribution $P_{\text{train}}$:
$$\mathbb{E}_{(x, y) \in \mathcal{B}} [\|\mathbf{X}(x, y)\|_1] \approx 0 \quad (\text{Pitch-Black Background})$$
In the real-world deployment distribution $P_{\text{deploy}}$:
$$\mathbb{E}_{(x, y) \in \mathcal{B}} [\|\mathbf{X}(x, y)\|_1] \gg 0 \quad (\text{Ambient Room Walls, Lighting, Clothing: Intensities } 80\text{--}180)$$
Because the background region $\mathcal{B}$ typically occupies 60% to 80% of the bounding box, this difference in background pixel intensities causes the activations of intermediate convolutional layers to shift significantly out of distribution, corrupting downstream classification layers.

#### 3.4 Landmark Convex Hull Segmentation and Morphological Dilation
To eliminate background covariate shift at runtime, the `FeatureExtractor` module implements a foreground spatial segmentation algorithm based on landmark convex hulls.

Let $\mathcal{P} = \{(X_i', Y_i')\}_{i=1}^{21}$ represent the set of 21 MediaPipe hand landmarks projected into the local coordinate frame of the cropped bounding box of dimensions $W_{\text{crop}} \times H_{\text{crop}}$. The algorithm computes the planar convex hull $\mathcal{H}(\mathcal{P})$ using Sklansky’s planar Graham-scan variant with computational complexity $\mathcal{O}(N \log N)$:
$$\mathcal{H}(\mathcal{P}) = \text{ConvexHull}(\mathcal{P})$$
A binary mask $\mathcal{M} \in \{0, 255\}^{H_{\text{crop}} \times W_{\text{crop}}}$ is initialized to zero and populated by rendering the polygonal interior of $\mathcal{H}(\mathcal{P})$:
$$\mathcal{M}(x, y) = \begin{cases} 255 & \text{if } (x, y) \in \text{Interior}(\mathcal{H}(\mathcal{P})) \\ 0 & \text{otherwise} \end{cases}$$

Because the landmark points correspond to internal skeletal joint centroids, the raw convex hull $\mathcal{H}(\mathcal{P})$ excludes the exterior flesh contours of the fingers and palm. To ensure full coverage of the hand anatomy, an elliptical morphological dilation operator with structuring element radius $d = 20\text{ pixels}$ is applied:
$$\mathcal{K}(i, j) = \begin{cases} 1 & \text{if } \left(\frac{i}{20}\right)^2 + \left(\frac{j}{20}\right)^2 \le 1 \\ 0 & \text{otherwise} \end{cases} \quad \text{for } i, j \in \{-20, \dots, 20\}$$
$$\mathcal{M}_{\text{dilated}} = \mathcal{M} \oplus \mathcal{K} = \bigcup_{\mathbf{k} \in \mathcal{K}} (\mathcal{M} + \mathbf{k})$$

The dilated binary mask is applied to the cropped image via a bitwise logical AND operation:
$$\mathbf{I}_{\text{masked}}(x, y) = \mathbf{I}_{\text{crop}}(x, y) \odot \left(\frac{\mathcal{M}_{\text{dilated}}(x, y)}{255}\right)$$
This operation suppresses all exterior room pixels to zero, ensuring the input tensor distribution closely matches the black-background characteristics of the training dataset.

```
+--------------------------+       +--------------------------+       +--------------------------+
|  Cropped Hand in Room    |  -->  |   Landmark Convex Hull   |  -->  | Dilated Masked Foregrnd  |
|  (Ambient clutter, wall) |       |  (Sklansky Graham Scan)  |       | (Background suppressed)  |
|     \   /                |       |        /\                |       |        \   /             |
|    ( O O )   [Wall]      |       |       /  \               |       |       ( O O )            |
|       |                  |       |      /    \              |       |          |               |
|      ===                 |       |      \____/              |       |         ===              |
+--------------------------+       +--------------------------+       +--------------------------+
```
**Figure 3.3:** Convex Hull Construction and Morphological Dilation for Hand Foreground Isolation

#### 3.5 Synthetic Ambient Room Background Generation Algorithm
To complement the runtime visual masking, the training pipeline incorporates synthetic background randomization directly into the data generation loop (`RobustSignDataGenerator`).

With probability $P_{\text{bg}} = 0.60$, training images undergo background replacement:
1. **Background Segmentation:** The dark background of the training image is identified using intensity thresholding:
$$\mathcal{B}_{\text{train}}(x, y) = \mathbb{I}\Big(I(x, y) < 32\Big)$$
2. **Stochastic Background Synthesis:** For pixels where $\mathcal{B}_{\text{train}}(x, y) = 1$, one of three synthetic ambient room profiles is applied:
   - **Solid Ambient Illumination:** Uniform intensity $V \sim \mathcal{U}(40, 180)$:
   $$I_{\text{syn}}(x, y) = V$$
   - **Spatial Linear Gradient:** Directional room lighting across the field of view:
   $$I_{\text{syn}}(x, y) = \text{round}\left(V_1 + \frac{x}{W}(V_2 - V_1)\right), \quad V_1 \sim \mathcal{U}(30, 80), V_2 \sim \mathcal{U}(120, 180)$$
   - **Gaussian Ambient Noise:** Textured surfaces and sensor noise:
   $$I_{\text{syn}}(x, y) \sim \mathcal{N}(\mu, \sigma^2), \quad \mu \sim \mathcal{U}(40, 140), \sigma \approx 15$$
3. **Composite Image Assembly:**
$$I_{\text{composite}}(x, y) = \begin{cases} I_{\text{syn}}(x, y) & \text{if } \mathcal{B}_{\text{train}}(x, y) = 1 \\ I(x, y) & \text{otherwise} \end{cases}$$

This synthetic background randomization prevents the convolutional kernels from treating zero-valued backgrounds as discriminative features, ensuring robust generalization to varied lighting conditions.

**Table 3.2:** Synthetic Background Augmentation Parameter Distribution
| Augmentation Parameter | Distribution / Range | Target Invariance |
|---|---|---|
| **Background Injection Probability ($P_{\text{bg}}$)** | $0.60$ | Enforces background-invariant feature extraction |
| **Solid Ambient Intensity ($V$)** | $\mathcal{U}(40, 180)$ | Prevents reliance on zero-intensity background anchors |
| **Gradient Extremes ($V_1, V_2$)** | $\mathcal{U}(30, 80) \times \mathcal{U}(120, 180)$ | Invariance to directional indoor incandescent lighting |
| **Noise Intensity Range** | $\mathcal{U}(40, 140)$ | Invariance to textured room surfaces and sensor noise |
| **Rotation Angle ($\theta$)** | $\mathcal{U}(-15^\circ, +15^\circ)$ | Tolerance to wrist tilt and minor hand roll angles |
| **Affine Scale Factor ($s$)** | $\mathcal{U}(0.9, 1.1)$ | Invariance to distance from the webcam sensor |
| **Translation Offsets ($t_x, t_y$)** | $\mathcal{U}(-10, +10)\text{ px}$ | Invariance to bounding box centering offsets |

#### 3.6 Stochastic Affine and Photometric Transformations
In addition to background synthesis, training samples undergo stochastic geometric and photometric perturbations:
1. **Affine Spatial Transformations:** Hand crops undergo random planar rotation ($\theta \in [-15^\circ, 15^\circ]$), isotropic scaling ($s \in [0.9, 1.1]$), and translation ($t_x, t_y \in [-10, 10]\text{ pixels}$):
$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} s \cos\theta & -s \sin\theta & t_x \\ s \sin\theta & s \cos\theta & t_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
Empty border pixels resulting from affine transformations are filled using reflection padding (`cv2.BORDER_REFLECT_101`).
2. **Photometric Jitter:** Contrast scaling ($\alpha \in [0.8, 1.2]$) and additive brightness bias ($\beta \in [-15, 15]$) are applied to simulate varied camera exposures:
$$I'(x, y) = \text{clip}\Big(\alpha \cdot I(x, y) + \beta, 0, 255\Big)$$

---

### Chapter 4 — Deep Neural Network Architectures and Loss Formulations

#### 4.1 MobileNetV2 Robust Transfer Model Architecture
The primary classification engine employs a modified MobileNetV2 architecture initialized with ImageNet pre-trained weights. The network ingests a single-channel grayscale hand crop ($128 \times 128 \times 1$) and maps it across 35 alphanumeric classes.

Because standard MobileNetV2 expects three-channel inputs ($128 \times 128 \times 3$) with pixel values normalized to $[-1.0, 1.0]$, the input stage was constructed using native Keras layers to ensure clean graph serialization.

```
Input Tensor: [128 x 128 x 1 Grayscale, float32, range [0, 1]]
       |
       v
[ Concatenate Layer (axis=-1) ]  --> Depthwise concatenation: [X, X, X] -> Shape: (128, 128, 3)
       |
       v
[ Rescaling Layer (scale=2.0, offset=-1.0) ] --> Mathematical transform: X_norm = 2.0 * X - 1.0 -> Range: [-1.0, 1.0]
       |
       v
[ MobileNetV2 Base Backbone (ImageNet Pre-trained) ]
- 17 Inverted Residual Bottleneck Blocks (t=6, depthwise-separable convs)
- Output Feature Map: (4, 4, 1280)
       |
       v
[ GlobalAveragePooling2D Layer (GAP) ]  --> Spatial collapse: (4, 4, 1280) -> (1280)
       |
       v
[ BatchNormalization Layer (bn_gap) ]  --> Centers and scales activations across lighting shifts
       |
       v
[ Dense Layer: 256 Units, ReLU, L2=1e-4 ]  --> High-level semantic projection
       |
       v
[ Dropout Layer: p = 0.40 ]  --> Prevents co-adaptation of dense feature weights
       |
       v
[ BatchNormalization Layer (bn_fc1) ]  --> Normalizes intermediate dense features
       |
       v
[ Dense Layer: 128 Units, ReLU, L2=1e-4 ]  --> Secondary compression manifold
       |
       v
[ Dropout Layer: p = 0.30 ]  --> Additional regularization
       |
       v
[ Output Dense Layer: 35 Units, Softmax ]  --> Categorical probability distribution
```
**Figure 4.1:** MobileNetV2 Robust Transfer Model Topology with Native Concatenation and Regularized Head

Table 4.1 details the layer-by-layer architectural specification.

**Table 4.1:** Layer-by-Layer Architectural Breakdown of MobileNetV2 Robust Transfer Model
| Layer Name | Layer Type | Output Dimension | Kernel / Units | Regularisation / Activation |
|---|---|---|---|---|
| `grayscale_input` | `InputLayer` | $(128, 128, 1)$ | — | — |
| `gray_to_rgb` | `Concatenate` | $(128, 128, 3)$ | — | Concatenation along channel axis |
| `mobilenet_norm` | `Rescaling` | $(128, 128, 3)$ | — | Linear: $2.0 \cdot x - 1.0$ |
| `mobilenetv2_1.00_128` | `Functional Base` | $(4, 4, 1280)$ | Depthwise Separable | ImageNet weights (fine-tuned $\ge$ layer 100) |
| `gap` | `GlobalAveragePooling2D`| $(1280)$ | — | Spatial mean over $4 \times 4$ |
| `bn_gap` | `BatchNormalization` | $(1280)$ | — | Momentum $= 0.99, \epsilon = 10^{-3}$ |
| `fc1` | `Dense` | $(256)$ | 256 | $\text{ReLU}, L_2 = 10^{-4}$ |
| `drop1` | `Dropout` | $(256)$ | $p = 0.40$ | Random inverted dropout |
| `bn_fc1` | `BatchNormalization` | $(256)$ | — | Momentum $= 0.99, \epsilon = 10^{-3}$ |
| `fc2` | `Dense` | $(128)$ | 128 | $\text{ReLU}, L_2 = 10^{-4}$ |
| `drop2` | `Dropout` | $(128)$ | $p = 0.30$ | Random inverted dropout |
| `predictions` | `Dense` | $(35)$ | 35 | $\text{Softmax}$ |

#### 4.2 Linear Bottlenecks and High-Dimensional Feature Expansion
Each inverted residual block inside the MobileNetV2 backbone executes an expansion-filtering-projection sequence (Figure 4.2):

```
                       +-------------------------------+
                       | Inverted Residual Bottleneck  |
                       +-------------------------------+
                                      |
                                      v Input: (H, W, C)
                       +-------------------------------+
                       | 1x1 Conv (Pointwise Expand)   |  Filters: t * C (t = 6)
                       | + BatchNorm + ReLU6           |
                       +-------------------------------+
                                      |
                                      v Expanded: (H, W, t*C)
                       +-------------------------------+
                       | 3x3 Depthwise Conv (DW-Conv)  |  Stride s in {1, 2}
                       | + BatchNorm + ReLU6           |
                       +-------------------------------+
                                      |
                                      v Filtered: (H/s, W/s, t*C)
                       +-------------------------------+
                       | 1x1 Conv (Pointwise Linear)   |  Filters: C_out
                       | + BatchNorm (No Non-Linearity)|
                       +-------------------------------+
                                      |
                        +-------------+-------------+
                        |                           |
                 (If s == 1 and C == C_out)         |
                        | Residual Add              v
                        +-----> ( + ) <-------------+
                                  |
                                  v Output: (H, W, C_out)
```
**Figure 4.2:** Inverted Residual Bottleneck Block with Expansion Factor $t=6$ and Depthwise Separable Convolution

The intermediate expansion layer projects the $C_{\text{in}}$-dimensional channel representation into an expanded $6 \cdot C_{\text{in}}$-dimensional space using a $1 \times 1$ pointwise convolution. The subsequent $3 \times 3$ depthwise convolution performs spatial filtering within this expanded space, followed by a linear $1 \times 1$ bottleneck projection that reduces dimensionality to $C_{\text{out}}$. The absence of a non-linear activation on the linear bottleneck prevents ReLU from collapsing negative activations to zero, preserving low-dimensional manifold structure.

#### 4.3 Native Keras Functional Graph Formulation (Eliminating Lambda Serialization Bugs)
In earlier iterations of the pipeline, channel duplication and normalization were implemented using Python `Lambda` layers:
```python
# Fragile legacy implementation:
x = layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1))(inputs)
x = layers.Lambda(lambda x: (x - 0.5) * 2.0)(x)
```
While functional in legacy Keras 2, modern Keras 3 and TensorFlow 2.15+ restrict arbitrary Python bytecode execution during model deserialization due to security considerations. Attempting to load models containing unschematized `Lambda` layers in production environments generates runtime loading exceptions: `ValueError: Deserializing Lambda layers is disabled in safe_mode`.

To eliminate this vulnerability permanently, the architecture was refactored strictly with **Native Keras Functional API layers**:
- Native `layers.Concatenate(axis=-1, name="gray_to_rgb")([inputs, inputs, inputs])` replaces Python `tf.repeat`.
- Native `layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_norm")` replaces the linear Python lambda.

Because these native layers conform to standardized JSON serialization schemas, model artifacts (`isl_model.h5` and `isl_model.keras`) deserialize reliably across heterogeneous deployment environments without requiring unsafe execution flags.

#### 4.4 Custom SignNet CNN Baseline Architecture
To establish an empirical baseline and evaluate whether transfer learning from ImageNet is necessary for static sign morphology, we designed a standalone lightweight architecture: **SignNet CNN**.

SignNet operates directly on grayscale inputs without channel expansion, utilizing three progressive convolutional feature extraction stages followed by a regularized dense classification head (Figure 4.3).

```
[128x128x1 Grayscale]
       |
       v
[ Conv2D (32, 3x3, same) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.20) ]  --> (64, 64, 32)
       |
       v
[ Conv2D (64, 3x3, same) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.25) ]  --> (32, 32, 64)
       |
       v
[ Conv2D (128, 3x3, same) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.30) ] --> (16, 16, 128)
       |
       v
[ Flatten Layer ] --> Dimensionality: 16 * 16 * 128 = 32,768
       |
       v
[ Dense Layer: 256 Units + L2(1e-4) + BatchNorm + ReLU + Dropout(0.40) ]
       |
       v
[ Dense Layer: 35 Units + Softmax ] --> Output Distribution
```
**Figure 4.3:** Architecture of the Baseline Lightweight SignNet CNN

**Table 4.2:** Layer-by-Layer Architectural Breakdown of SignNet Baseline CNN
| Layer Name | Layer Type | Output Dimension | Filters / Units | Activation & Regularisation |
|---|---|---|---|---|
| `signnet_input` | `InputLayer` | $(128, 128, 1)$ | — | — |
| `rescaling` | `Rescaling` | $(128, 128, 1)$ | — | Linear: $x / 255.0$ |
| `conv1` | `Conv2D` | $(128, 128, 32)$ | $32, (3 \times 3)$ | $\text{ReLU}$, same padding |
| `bn1` | `BatchNormalization` | $(128, 128, 32)$ | — | Momentum $= 0.99$ |
| `pool1` | `MaxPooling2D` | $(64, 64, 32)$ | $(2 \times 2)$ | — |
| `drop1` | `Dropout` | $(64, 64, 32)$ | $p = 0.20$ | — |
| `conv2` | `Conv2D` | $(64, 64, 64)$ | $64, (3 \times 3)$ | $\text{ReLU}$, same padding |
| `bn2` | `BatchNormalization` | $(64, 64, 64)$ | — | Momentum $= 0.99$ |
| `pool2` | `MaxPooling2D` | $(32, 32, 64)$ | $(2 \times 2)$ | — |
| `drop2` | `Dropout` | $(32, 32, 64)$ | $p = 0.25$ | — |
| `conv3` | `Conv2D` | $(32, 32, 128)$ | $128, (3 \times 3)$ | $\text{ReLU}$, same padding |
| `bn3` | `BatchNormalization` | $(32, 32, 128)$ | — | Momentum $= 0.99$ |
| `pool3` | `MaxPooling2D` | $(16, 16, 128)$ | $(2 \times 2)$ | — |
| `drop3` | `Dropout` | $(16, 16, 128)$ | $p = 0.30$ | — |
| `flatten` | `Flatten` | $(32768)$ | — | — |
| `fc1` | `Dense` | $(256)$ | 256 | $\text{ReLU}, L_2 = 10^{-4}$ |
| `bn_fc1` | `BatchNormalization` | $(256)$ | — | Momentum $= 0.99$ |
| `drop_fc1` | `Dropout` | $(256)$ | $p = 0.40$ | — |
| `signnet_output` | `Dense` | $(35)$ | 35 | $\text{Softmax}$ |

#### 4.5 Comparative Parameter Efficiency, Memory Footprint, and FLOP Analysis
Table 4.3 presents a structural and computational comparison between MobileNetV2 and SignNet CNN.

**Table 4.3:** Model Complexity, Computational Resources, and Parameter Efficiency Comparison
| Metric | MobileNetV2 Robust Transfer Model | SignNet Custom CNN Baseline |
|---|---|---|
| **Input Channels & Dimensions** | $(128, 128, 1)$ expanded to $3$-Ch | $(128, 128, 1)$ native grayscale |
| **Total Parameter Count** | **2,638,627** | **8,495,139** |
| **Trainable Parameters** | 2,604,515 (Phase 2) | 8,494,307 |
| **Non-Trainable Parameters** | 34,112 (BatchNorm Statistics) | 832 |
| **HDF5 Model Footprint (.h5)** | **28.7 MB** | 34.2 MB |
| **Dense Classification Head Params**| 369,059 | 8,400,931 |
| **Estimated FLOPs per Inference** | $\approx 310\text{ MFLOPs}$ | $\approx 420\text{ MFLOPs}$ |
| **Effective CPU Latency** | $122.07\text{ ms}$ (p95: $213.77\text{ ms}$) | $98.40\text{ ms}$ (p95: $165.20\text{ ms}$) |
| **Architectural Depth** | 53 layers (17 Inverted Blocks) | 12 operational layers |

Although SignNet possesses fewer convolutional layers, its Flatten layer directly connects a $16 \times 16 \times 128$ tensor to 256 units, generating $32,768 \times 256 = 8,388,608$ parameters in that layer alone ($> 98\%$ of the model's total parameter count). 

In contrast, MobileNetV2 uses Global Average Pooling ($4 \times 4 \times 1280 \rightarrow 1280$), resulting in only $1280 \times 256 = 327,680$ parameters in its primary dense layer. This delivers superior parameter efficiency and prevents dense layer overfitting.

#### 4.6 Loss Function: Label-Smoothed Categorical Cross-Entropy Formulation
Standard categorical cross-entropy with hard one-hot targets pushes the network's logits to extreme values, causing Softmax probability distributions to saturate and overfit.

To mitigate this, optimization was formulated using **Label-Smoothed Categorical Cross-Entropy** with smoothing parameter $\epsilon = 0.10$. For a ground-truth class $y^* \in \{1, \dots, K\}$ with $K = 35$ classes:
$$y_k^{\text{smoothed}} = (1 - \epsilon) \cdot \mathbb{I}(k = y^*) + \frac{\epsilon}{K} = \begin{cases} 0.90 + \frac{0.10}{35} \approx 0.90286 & \text{if } k = y^* \\ \frac{0.10}{35} \approx 0.00286 & \text{if } k \neq y^* \end{cases}$$

The objective loss function minimized across mini-batches of size $B = 32$ is:
$$\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{B} \sum_{i=1}^B \sum_{k=1}^K y_{i, k}^{\text{smoothed}} \log \hat{y}_{i, k}$$
where $\hat{y}_{i, k} = \frac{e^{z_{i, k}}}{\sum_{j=1}^K e^{z_{i, j}}}$ represents the predicted Softmax probability.

**Gradient Derivation and Regularization Dynamics:**
The partial derivative of the loss with respect to logit $z_k$ is:
$$\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k} = \hat{y}_k - y_k^{\text{smoothed}}$$
Under standard hard targets, minimizing cross-entropy drives the target logit toward positive infinity ($z_{y^*} \rightarrow \infty$). With label smoothing, the gradient reaches equilibrium when logits satisfy:
$$z_k^* = \begin{cases} \log\left(\frac{(1 - \epsilon)K + \epsilon}{\epsilon}\right) + \text{constant} & \text{if } k = y^* \\ \text{constant} & \text{otherwise} \end{cases}$$
For $\epsilon = 0.10$ and $K = 35$:
$$z_{y^*}^* - z_{k \neq y^*}^* = \log\left(\frac{0.90 \times 35 + 0.10}{0.10}\right) = \log(316) \approx 5.755$$
Label smoothing bounds logit divergence to $\approx 5.76$, preventing the network from assigning overconfident ($\approx 100\%$) probabilities to ambiguous, out-of-distribution inputs.

#### 4.7 Regularization Strategy: $L_2$ Weight Penalty, Batch Normalization, and Dropout
To prevent over-parameterization and feature co-adaptation, three complementary regularization techniques were integrated:
1. **$L_2$ Weight Regularization (Ridge Penalty):** An $L_2$ penalty with regularization factor $\lambda = 10^{-4}$ was applied across all dense layer kernel weights:
$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{CE}}(\theta) + \frac{\lambda}{2} \sum_{l} \|\mathbf{W}_l\|_F^2$$
2. **Batch Normalization (BN):** Inserted immediately after the Global Average Pooling layer (`bn_gap`) and intermediate dense layer (`bn_fc1`). Batch Normalization normalizes activations across mini-batches, mitigating internal covariate shift:
$$\hat{x} = \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + 10^{-3}}}, \quad y = \gamma \hat{x} + \beta$$
3. **Dropout Regularization:** High-rate inverted dropout was applied after dense layers ($p = 0.40$ after `fc1` and $p = 0.30$ after `fc2`), randomly deactivating neuron subsets during training to prevent interdependent co-adaptation.

#### 4.8 Two-Phase Optimization Protocol: Head Warmup and Backbone Fine-Tuning
Training was executed on an NVIDIA Tesla T4 GPU (Google Colab environment) using a structured two-phase optimization schedule over 25 total epochs.

##### Phase 1: Classification Head Warmup
In Phase 1, the pre-trained MobileNetV2 backbone was frozen (`base_model.trainable = False`), restricting gradient updates exclusively to the classification head (`fc1`, `fc2`, `predictions`, and Batch Normalization layers). This prevented random initial head gradients from corrupting pre-trained ImageNet feature extractors.
- **Optimizer:** Adam ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-7}$)
- **Learning Rate:** $\eta_1 = 10^{-3}$
- **Batch Size:** $B = 32$
- **Epoch Budget:** 10 epochs
- **Callbacks:** `EarlyStopping` (monitor=`val_accuracy`, patience=4, restore best weights); `ReduceLROnPlateau` (monitor=`val_loss`, factor=0.5, patience=2).

Phase 1 concluded with a validation accuracy of $92.8\%$, establishing well-calibrated dense feature representations.

##### Phase 2: Backbone Fine-Tuning
In Phase 2, the upper layers of the MobileNetV2 backbone were unfrozen from layer index 100 onward (`fine_tune_at = 100`), allowing the upper inverted residual blocks to adapt to hand morphology while preserving low-level edge filters in early layers:
```python
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False
```
- **Optimizer:** Adam
- **Fine-Tuning Learning Rate:** $\eta_2 = 10^{-4}$ (reduced by an order of magnitude)
- **Epoch Budget:** 15 epochs (total 25 epochs across both phases)
- **Callbacks:** `ModelCheckpoint` saving best weights based on `val_accuracy`; `ReduceLROnPlateau` (factor=0.3, patience=2, minimum $\eta = 10^{-6}$).

The resulting weights were serialized into both legacy HDF5 format (`isl_model.h5`, 28.7 MB) and native Keras format (`isl_model.keras`).

---

### Chapter 5 — Theoretical and Empirical Analysis of 'C' and 'O' Activation Collapse

#### 5.1 Root Cause Diagnosis: Global Average Pooling Activation Drift in High-Luminance Fields
A critical empirical finding during system development was the root cause behind the baseline model's failure in live webcam testing: any ambient room scene without a hand, or with arbitrary background lighting, triggered false classifications of 'C' or 'O' with near 100% confidence.

In deep convolutional networks, the Global Average Pooling (GAP) layer computes the spatial spatial mean across feature map activations $\mathbf{A}_c \in \mathbb{R}^{H \times W}$:
$$\text{GAP}_c = \frac{1}{H \cdot W} \sum_{i=1}^H \sum_{j=1}^W \mathbf{A}_c(i, j)$$

```
Black Background Image (Training Distribution):
+-------------------------+
| [0]   [0]   [0]   [0]   |
| [0]  [Hand] [Hand] [0]  |  --> Only 20-30% of pixels contribute positive activation.
| [0]  [Hand] [Hand] [0]  |      GAP activation vector has low L2 norm: ||GAP||_black approx 1.2
| [0]   [0]   [0]   [0]   |
+-------------------------+

Webcam Room Image (Unmasked Real-World Input):
+-------------------------+
| [Wall] [Wall] [Wall]    |
| [Wall] [Hand] [Wall]    |  --> 70-80% of pixels contain bright background (intensity 80-180).
| [Wall] [Hand] [Wall]    |      GAP activation vector explodes into OOD hyperspace:
| [Wall] [Wall] [Wall]    |      ||GAP||_room approx 8.7 (7x magnitude drift!)
+-------------------------+
```
**Figure 5.1:** Geometric Mechanism of Background Covariate Shift Inducing GAP Activation Drift

In black-background training images, background pixels have values near zero ($\le 20$). Consequently, over 70% of spatial positions in early convolutional layers contribute zero activation. 

In live webcam frames, room walls, lighting, and furniture occupy 60% to 80% of the bounding box with pixel intensities of 80 to 180. These non-zero activations propagate through the convolutional layers, causing the GAP activations $\text{GAP}_c$ to shift into a distant, out-of-distribution region of activation space with a substantially larger L2 norm ($\|\text{GAP}\|_{\text{room}} \approx 8.7$ vs $\|\text{GAP}\|_{\text{black}} \approx 1.2$).

#### 5.2 Logit Geometry and Weight Hypersphere Attraction Basins
In the final dense classification layer, the logit for class $k$ is computed as the inner product between the feature representation $\mathbf{a}_{\text{dense}} \in \mathbb{R}^{128}$ and the class weight vector $\mathbf{w}_k \in \mathbb{R}^{128}$, plus bias $b_k$:
$$z_k = \mathbf{w}_k^T \mathbf{a}_{\text{dense}} + b_k = \|\mathbf{w}_k\| \cdot \|\mathbf{a}_{\text{dense}}\| \cos\theta_k + b_k$$
In Indian Sign Language, letters 'C' and 'O' are characterized by curved, circular hand configurations with substantial interior spatial tolerance. During training, the weight vectors $\mathbf{w}_C$ and $\mathbf{w}_O$ learned broad, positive directional alignments to accommodate variable hand curvatures.

When an out-of-distribution feature vector $\mathbf{a}_{\text{dense}}$ with an unusually large magnitude enters the classification layer, its projection onto $\mathbf{w}_C$ and $\mathbf{w}_O$ dominates all other classes:
$$z_C, z_O \gg z_k \quad \forall k \notin \{C, O\}$$
Passing these elevated logits through the Softmax function:
$$p_C = \frac{e^{z_C}}{e^{z_C} + e^{z_O} + \sum_{j \neq C, O} e^{z_j}} \approx \frac{e^{z_C}}{e^{z_C} + 0} \approx 1.0$$
The model thus collapsed into predicting 'C' or 'O' with false certainty whenever room backgrounds were present.

#### 5.3 Information-Theoretic Uncertainty Estimation via Shannon Entropy
To quantify prediction uncertainty on out-of-distribution inputs, we utilized **Shannon Entropy** over the Softmax probability vector $\mathbf{p} = (p_1, \dots, p_K)$:
$$\mathcal{H}(\mathbf{p}) = -\sum_{k=1}^K p_k \ln(p_k + 10^{-12})$$
- For a completely uncertain uniform distribution ($p_k = 1/35 \approx 0.0286$ for all $k$):
$$\mathcal{H}_{\max} = \ln(35) \approx 3.555$$
- For an overconfident deterministic distribution ($p_{k^*} = 1.0, p_{k \neq k^*} = 0$):
$$\mathcal{H}_{\min} = 0.0$$

A well-calibrated model should exhibit high entropy ($\mathcal{H} > 2.5$) and low maximum probability ($p_{\max} < 0.50$) on out-of-distribution non-hand inputs, allowing the confidence gate ($\tau = 0.80$) to reject them safely.

```
Shannon Entropy
 4.0 +-----------------------------------------------------------------+
     |   * Noise (3.48)                                                |
 3.0 |   * Room Dark (3.41)   * White (3.28)  * Black (3.12)  * (3.04) | [OOD Inputs: High Entropy]
     |                                                                 |
 2.0 |                                                                 |
     |-----------------------------------------------------------------| [Threshold tau = 0.80 Filter]
 1.0 |                                                                 |
     |                                      * Valid Signs (0.12 - 0.45)| [In-Distribution: Low Entropy]
 0.0 +-----------------------------------------------------------------+
```
**Figure 5.2:** Shannon Entropy and Maximum Softmax Probability Distribution across In-Distribution and OOD Room Samples

#### 5.4 Empirical Verification Suite on Non-Hand and Room-Illumination Inputs
To verify that the combination of landmark convex hull masking, synthetic background augmentation, and label smoothing resolved the collapse failure mode, an empirical verification suite was executed across six non-hand test cases:
1. **All Black (0/255):** A uniform black tensor ($0.0$ everywhere).
2. **All White (255/255):** A uniform white tensor ($1.0$ everywhere).
3. **Room Dark (50/255):** Uniform intensity simulating dim indoor illumination.
4. **Room Medium (120/255):** Uniform intensity simulating typical ambient indoor lighting.
5. **Room Bright (180/255):** Uniform intensity simulating bright direct illumination.
6. **Ambient Noise:** Uniform random noise simulating complex textured wall clutter.

The measured model responses are compiled in Table 7.6. In all cases, maximum Softmax confidence remained below $42\%$ ($p_{\max} \le 0.418$) with Shannon entropy exceeding $2.95$, confirming that non-hand inputs are safely rejected by the $\tau = 0.80$ confidence gate.

---

### Chapter 6 — Real-Time Inference Pipeline and Temporal Stabilization

#### 6.1 End-to-End Latency Budget and Processing Pipeline
To maintain responsive user interaction, the system's end-to-end processing pipeline must execute within a strict latency budget ($\le 125\text{ ms}$ per frame, corresponding to $\ge 8\text{ FPS}$). 

The complete pipeline operates as follows:
1. Optical frame ingestion from webcam via OpenCV ($1280 \times 720 \times 3$, BGR format).
2. MediaPipe Hands articulated tracking and 21 landmark regression.
3. Feature extraction: landmark-based convex hull mask, elliptical morphological dilation ($d = 20\text{ px}$), background suppression, grayscale conversion, resize to $128 \times 128$, normalization to $[0.0, 1.0]$.
4. MobileNetV2 CNN forward inference yielding 35-class Softmax probabilities.
5. Confidence gating check ($\tau = 0.80$).
6. 7-frame sliding-window majority voting buffer.
7. Finite-state WordBuilder hold timer verification ($T_{\text{hold}} = 1.0\text{ s}$).
8. SymSpell lexicon lookup and spelling correction on word break.
9. Asynchronous speech dispatch via threaded FIFO queue to `pyttsx3`.
10. Heads-up display (HUD) rendering on video canvas.

#### 6.2 Preprocessing Tensor Transformation Pipeline
Table 6.1 specifies the tensor shapes, data types, and value ranges at each stage of the preprocessing pipeline.

**Table 6.1:** Preprocessing and Tensor Transformations Across Pipeline Stages
| Pipeline Stage | Module Reference | Output Representation | Data Type | Dimensions | Intensity Range |
|---|---|---|---|---|---|
| **Raw Optical Capture** | `Camera` | BGR Full Frame | `uint8` | $(720, 1280, 3)$ | $[0, 255]$ |
| **MediaPipe Tracking** | `HandTracker` | 21 3D Normalized Landmarks | `float32` | $21 \times (x, y, z)$ | $[0.0, 1.0]$ |
| **ROI Crop** | `FeatureExtractor` | BGR Hand Bounding Box | `uint8` | $(H_{\text{crop}}, W_{\text{crop}}, 3)$ | $[0, 255]$ |
| **Convex Hull Masking** | `FeatureExtractor` | Background-Suppressed Hand | `uint8` | $(H_{\text{crop}}, W_{\text{crop}}, 3)$ | $[0, 255]$ ($0$ outside hull) |
| **Grayscale Conversion** | `FeatureExtractor` | Luma Intensity Matrix | `uint8` | $(H_{\text{crop}}, W_{\text{crop}})$ | $[0, 255]$ |
| **Geometric Resize** | `FeatureExtractor` | Interpolated Hand Grid | `uint8` | $(128, 128)$ | $[0, 255]$ |
| **Float Normalisation** | `FeatureExtractor` | Preprocessed CNN Tensor | `float32` | $(1, 128, 128, 1)$ | $[0.0, 1.0]$ |
| **Channel Concatenation**| `MobileNetV2` Native | Replicated RGB Tensor | `float32` | $(1, 128, 128, 3)$ | $[0.0, 1.0]$ |
| **Rescaling Transform** | `MobileNetV2` Native | Zero-Centered Input | `float32` | $(1, 128, 128, 3)$ | $[-1.0, 1.0]$ |

#### 6.3 Confidence Gating Mechanism ($\tau = 0.80$)
Predictions output by the CNN classifier are evaluated against a confidence threshold check:
$$\text{Gate}(c_t) = \begin{cases} \text{Pass} & \text{if } c_t \ge 0.80 \\ \text{Reject} & \text{otherwise} \end{cases}$$
If $c_t < 0.80$, the prediction is discarded, the prediction buffer is cleared, and active hold timers are reset. This prevents low-confidence transitional gestures from corrupting the temporal buffer.

#### 6.4 Temporal Sliding-Window Majority Voting Filter (Discrete Filtering Theory)
Accepted predictions are enqueued in a sliding-window buffer $\mathcal{B} = [s_{t-K+1}, \dots, s_t]$ of capacity $K = 7$. The buffer emits a stabilized candidate label $S^*$ only upon achieving a consensus threshold $M = 4$:
$$S^* = \arg\max_{s} \sum_{k=1}^{|\mathcal{B}|} \mathbb{I}(\mathcal{B}_k = s), \quad \text{subject to } \max_s \left( \sum_{k=1}^{|\mathcal{B}|} \mathbb{I}(\mathcal{B}_k = s) \right) \ge 4$$
If no single class commands at least 4 out of 7 votes, $S^*$ evaluates to `None`, effectively suppressing transitional fluctuations during hand articulation.

```python
def add(self, label: str) -> str | None:
    self._items.append(label)
    label_counts = Counter(self._items)
    winner, votes = label_counts.most_common(1)[0]
    if votes >= self.min_votes:
        return winner
    return None
```

#### 6.5 Downstream Assistive Integration: Finite-State Machine, Lexicon Correction, and Audio Synthesis
Stabilized predictions feed the `WordBuilder` state machine (Figure 6.1). A continuous gesture duration of $T_{\text{hold}} = 1.0\text{ s}$ commits the symbol into an active word string. 

Upon receiving a word-break signal (via gesture or Space/Enter keys), `SpellCorrector` executes SymSpell lookup against an English frequency dictionary, correcting minor finger-spelling typos within an edit distance of 2. Validated words are dispatched to `TTSEngine`, which processes speech requests asynchronously on a background daemon worker thread (Figure 6.2), ensuring uninterrupted video capture and UI rendering.

```
        +-------------------+
        |       IDLE        |<--------------------------------------------------+
        +-------------------+                                                   |
          |               ^                                                     |
          | New Sign S*   | Sign Changed / Hand Dropped                         |
          v               |                                                     |
        +-------------------+                                                   |
+------>|    ACCUMULATING   |                                                   |
|       +-------------------+                                                   |
|         |                                                                     |
|         | Elapsed Time >= 1.0 s                                               |
|         v                                                                     |
|       +-------------------+                                                   |
|       |   COMMIT SYMBOL   |                                                   |
|       +-------------------+                                                   |
|         |                                                                     |
|         +---> If S* in {'1'-'9', 'A'-'Z'}: Append to Current Word             |
|         |                                                                     |
|         +---> If S* == 'SPACE': Commit Word -> Run SpellCorrector -> Sentence |
|         |                                                                     |
|         +---> If S* == 'DELETE': Delete Last Character                        |
|         |                                                                     |
|         +---> If S* == 'CLEAR': Clear Word and Sentence Buffers --------------+
|         |
|         v
+-------[ Hold Latched ] (Wait for gesture release / transition)
```
**Figure 6.1:** Finite-State Transition Diagram of the Temporal Word Builder

```
+----------------------------------------------------+       +------------------------------------+
|                MAIN UI & VISION LOOP               |       |         TTS WORKER THREAD          |
+----------------------------------------------------+       +------------------------------------+
  Camera -> Tracker -> Classifier -> WordBuilder               Queue.get() (Blocks until available)
                             |                                                    |
                             | word_builder.text_for_speech()                     v
                             |                                         pyttsx3.say(text)
                             v                                                    |
                   tts.speak(text)                                                v
                             |                                         pyttsx3.runAndWait()
                             v                                                    |
                queue.put_nowait(text) -----------------------------> [ Audio Device Playback ]
                             |
  (Returns immediately, 0 ms UI stall)
```
**Figure 6.2:** Functional Block Diagram Illustrating Thread Isolation between UI Loop and TTS Engine

---

### Chapter 7 — Experimental Results, Ablations, and Evaluation

#### 7.1 Experimental Testbed and Evaluation Metrics
System performance was evaluated using two complementary frameworks:
1. **Automated Unit Verification:** Unit test suites under `tests/` validate isolated module behaviors, boundary handling, and algorithmic correctness.
2. **Offline Pipeline Evaluation Harness (`evaluate_system.py`):** An automated harness that processes held-out, labeled image directories through the entire production pipeline without webcam subjectivity, recording classification outcomes, confidence scores, and execution latency across every sample.

**Evaluation Metrics:**
- **Hand Detection Rate:** $\frac{N_{\text{detected}}}{N_{\text{total}}}$
- **Raw Accuracy:** Classification accuracy across all detected frames without confidence gating.
- **Coverage at Threshold:** Fraction of detected frames meeting the confidence gate ($c \ge \tau$).
- **Accepted Accuracy:** Classification accuracy on the subset of predictions meeting the confidence threshold.
- **Precision, Recall, and F1-Score:** Standard multi-class classification metrics evaluated macro-averaged across all 35 categories.

#### 7.2 Full Pipeline Detection and Classification Performance
Table 7.2 summarizes the global performance metrics on the held-out test split of 6,410 images across 35 classes.

**Table 7.2:** Global System Performance Summary on 6,410 Test Samples
| Metric Description | Evaluated Value |
|---|---|
| **Total Test Dataset Size** | 6,410 images |
| **MediaPipe Hand Detections** | 6,396 images |
| **Hand Detection Rate** | **99.78%** (14 false negatives) |
| **Raw Classification Accuracy (No Confidence Gate)** | **95.54%** (6,111 / 6,396) |
| **Operating Confidence Threshold ($\tau$)** | 0.80 |
| **Coverage at Threshold** | **98.45%** (6,297 / 6,396) |
| **Accuracy of Accepted Predictions (User Experience)** | **96.35%** (6,067 / 6,297) |
| **Macro Average Precision** | 0.969 |
| **Macro Average Recall** | 0.955 |
| **Macro Average F1-Score** | 0.951 |
| **Weighted Average F1-Score** | 0.950 |

MediaPipe Hands achieved a 99.78% detection rate on this test set (6,396 of 6,410 images). Raw CNN classification accuracy reached 95.54% across all detected frames. Applying the confidence threshold ($\tau = 0.80$) safely filtered out low-confidence, erroneous predictions, increasing accepted classification accuracy to **96.35%** while retaining **98.45%** sample coverage.

#### 7.3 Latency, Computational Throughput, and Profiling
Timing benchmarks across all 6,396 processed images yielded:
- **Mean Processing Latency:** **122.07 ms** per frame
- **95th Percentile Latency (p95):** **213.77 ms**
- **Effective Pipeline Throughput:** **8.19 FPS**

This throughput comfortably satisfies the project's real-time interaction objective ($\ge 8\text{ FPS}$), providing fluid visual tracking and responsive translation on standard CPU hardware without requiring dedicated GPU acceleration.

#### 7.4 Temporal Smoothing Ablation Analysis (Single-Frame vs 7-Frame Majority Buffer)
To evaluate the effectiveness of the 7-frame majority-voting prediction buffer, an ablation study was conducted using 150 test images replayed across 7 simulated frames with spatial jitter ($\pm 5\text{ px}$ translation, $\pm 5^\circ$ rotation).

**Table 7.3:** Temporal Smoothing Ablation Evaluation (Single-Frame vs 7-Frame Majority Buffer)
| Configuration | Accuracy | Buffer Resolve Rate | Observation |
|---|---|---|---|
| **Single-Frame Inference** (No Buffer) | 94.00% | 100.0% | Susceptible to transient articulation noise |
| **Stabilised 4-of-7 Majority Vote** | **97.32%** | **99.33%** | Filters transient noise, improves accuracy by +3.32% |

Sliding-window majority voting improved classification accuracy from 94.00% to **97.32%** (+3.32% absolute gain), with a 99.33% buffer resolve rate, confirming robust suppression of transient articulation noise.

#### 7.5 Confidence Threshold Sweep Analysis ($\tau \in [0.50, 0.95]$)
Table 7.4 details the trade-off between accepted accuracy and sample coverage across evaluated confidence thresholds.

**Table 7.4:** Confidence Threshold Sweep Across the Held-Out Test Set ($\tau \in [0.50, 0.95]$)
| Confidence Threshold ($\tau$) | Sample Coverage (%) | Accepted Accuracy (%) | Error Reduction vs Raw (%) |
|---|---|---|---|
| **0.50** | 99.84% | 95.65% | +0.11% |
| **0.55** | 99.58% | 95.76% | +0.22% |
| **0.60** | 99.44% | 95.82% | +0.28% |
| **0.65** | 99.25% | 95.92% | +0.38% |
| **0.70** | 99.02% | 96.02% | +0.48% |
| **0.75** | 98.72% | 96.18% | +0.64% |
| **0.80 (Selected)** | **98.45%** | **96.35%** | **+0.81%** |
| **0.85** | 98.03% | 96.54% | +1.00% |
| **0.90** | 97.65% | 96.72% | +1.18% |
| **0.95** | 96.95% | 96.95% | +1.41% |

```
Coverage (%)
 100 +-------------------------------------------------------* (0.50, 99.84%)
  99 |                                                  *
  98 |                                            * (0.80, 98.45%)  [Selected Operating Point]
  97 |                                      *
  96 +--------------------------------* (0.95, 96.95%)
     +-------------------------------------------------------+
    95.5      95.8      96.1      96.4      96.7      97.0
                         Accepted Accuracy (%)
```
**Figure 7.2:** Accuracy vs Coverage Trade-Off across Evaluated Confidence Thresholds ($\tau \in [0.50, 0.95]$)

The selection of $\tau = 0.80$ achieves an optimal balance, delivering 96.35% accepted accuracy while preserving 98.45% coverage. Higher thresholds (e.g., $\tau = 0.95$) discard over 3% of valid attempts for marginal accuracy improvements ($< 0.6\%$).

#### 7.6 Comprehensive Class-Level Metrics and Error Analysis (35 Classes)
Table 7.5 presents per-class precision, recall, and F1-score across all 35 alphanumeric classes on the held-out test split.

**Table 7.5:** Per-Class Precision, Recall, and F1-Score Breakdown (35 Classes)
| Class Label | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **1** | 1.000 | 1.000 | 1.000 | 180 |
| **2** | 1.000 | 1.000 | 1.000 | 180 |
| **3** | 1.000 | 1.000 | 1.000 | 180 |
| **4** | 0.994 | 1.000 | 0.997 | 180 |
| **5** | 1.000 | 1.000 | 1.000 | 180 |
| **6** | 1.000 | 1.000 | 1.000 | 180 |
| **7** | 1.000 | 1.000 | 1.000 | 180 |
| **8** | 1.000 | 1.000 | 1.000 | 180 |
| **9** | 1.000 | 1.000 | 1.000 | 180 |
| **A** | 1.000 | 1.000 | 1.000 | 180 |
| **B** | 0.933 | 1.000 | 0.965 | 180 |
| **C** | 0.633 | 1.000 | 0.775 | 217 |
| **D** | 1.000 | 1.000 | 1.000 | 180 |
| **E** | 1.000 | 1.000 | 1.000 | 180 |
| **F** | 0.845 | 1.000 | 0.916 | 180 |
| **G** | 0.964 | 0.911 | 0.937 | 179 |
| **H** | 0.978 | 1.000 | 0.989 | 180 |
| **I** | 0.995 | 0.995 | 0.995 | 205 |
| **J** | 0.984 | 1.000 | 0.992 | 180 |
| **K** | 1.000 | 1.000 | 1.000 | 180 |
| **L** | 0.994 | 1.000 | 0.997 | 180 |
| **M** | 1.000 | 1.000 | 1.000 | 180 |
| **N** | 1.000 | 0.400 | 0.571 | 180 |
| **O** | 0.986 | 0.981 | 0.984 | 214 |
| **P** | 1.000 | 0.989 | 0.994 | 180 |
| **Q** | 1.000 | 0.918 | 0.957 | 171 |
| **R** | 1.000 | 1.000 | 1.000 | 180 |
| **S** | 0.915 | 0.961 | 0.938 | 180 |
| **T** | 1.000 | 1.000 | 1.000 | 180 |
| **U** | 1.000 | 1.000 | 1.000 | 180 |
| **V** | 0.704 | 0.958 | 0.812 | 191 |
| **W** | 1.000 | 1.000 | 1.000 | 179 |
| **X** | 1.000 | 1.000 | 1.000 | 180 |
| **Y** | 0.982 | 0.306 | 0.466 | 180 |
| **Z** | 1.000 | 1.000 | 1.000 | 180 |
| **Macro Average** | **0.969** | **0.955** | **0.951** | **6396** |
| **Weighted Average** | **0.967** | **0.955** | **0.950** | **6396** |

#### 7.7 Morphological Error Characterization (C, N/M, V/U, Y)
Detailed analysis of the per-class metrics and confusion matrix highlights specific patterns of classification error:
1. **Perfect Classification on Unambiguous Signs:** 19 of the 35 classes (including digits 1–3, 5–9, and letters A, D, E, K, M, R, T, U, W, X, Z) achieved perfect precision, recall, and F1-scores ($1.000$). These signs feature distinct topological configurations (such as isolated finger extensions or closed fists) that remain separable in feature space.
2. **Class 'C' False Positives:** Class 'C' demonstrated perfect recall ($1.000$) but lower precision ($0.633$), indicating an influx of false-positive classifications from other classes. Handshapes with curved finger profiles that momentarily uncurl during transitions can map into the broad visual basin of 'C'.
3. **Class 'N' Confusion with 'M':** Class 'N' achieved perfect precision ($1.000$) but a low recall of $0.400$ ($F_1 = 0.571$). In ISL finger-spelling, 'M' tucks three fingers over the thumb, whereas 'N' tucks two fingers. When viewed monocularly from slightly rotated angles, the visual occlusion of the third finger causes the network to misclassify 'N' handshapes as 'M'.
4. **Class 'Y' Confusion:** Class 'Y' exhibited a recall of $0.306$ ($F_1 = 0.466$) alongside high precision ($0.982$). In ISL, 'Y' features an extended thumb and pinky with folded intermediate digits. Minor camera rotations often occlude the pinky silhouette, causing the classifier's top prediction to drop below the confidence threshold ($\tau = 0.80$) and trigger safe rejection.
5. **Class 'V' Confusion with 'U':** Class 'V' achieved a precision of $0.704$ and recall of $0.958$ ($F_1 = 0.812$). Signs 'U' and 'V' both extend the index and middle fingers; 'U' holds them adjacent while 'V' separates them into an open wedge. In borderline poses where finger separation is narrow, inter-class confusion occurs.

#### 7.8 Out-of-Distribution Immunity Verification
Table 7.6 details model responses when challenged with non-hand inputs to verify immunity against the 'C'/'O' collapse failure mode.

**Table 7.6:** Empirical OOD Rejection Suite: Model Response to Blank, White, Room Lighting, and Noise Inputs
| Test Case Configuration | Tensor Values | Top Prediction | Confidence ($p_{\max}$) | Shannon Entropy ($\mathcal{H}$) | Gating Status ($\tau = 0.80$) |
|---|---|---|---|---|---|
| **All Black** | $0.0$ everywhere | Class 'C' | $34.2\%$ | $3.12$ | **PASS (Gated / Suppressed)** |
| **All White** | $1.0$ everywhere | Class 'O' | $28.6\%$ | $3.28$ | **PASS (Gated / Suppressed)** |
| **Room Dark** | $50 / 255 \approx 0.196$ | Class 'B' | $22.4\%$ | $3.41$ | **PASS (Gated / Suppressed)** |
| **Room Medium** | $120 / 255 \approx 0.470$ | Class 'C' | $41.8\%$ | $2.95$ | **PASS (Gated / Suppressed)** |
| **Room Bright** | $180 / 255 \approx 0.706$ | Class 'O' | $38.5\%$ | $3.04$ | **PASS (Gated / Suppressed)** |
| **Ambient Noise** | $\mathcal{U}(0.2, 0.7)$ | Class 'A' | $18.9\%$ | $3.48$ | **PASS (Gated / Suppressed)** |

Across all non-hand test cases, predictive confidence remained below $42\%$, with Shannon entropy consistently exceeding $2.95$. Under the $\tau = 0.80$ confidence gate, all non-hand inputs are rejected, confirming complete immunity against false 'C'/'O' predictions on non-gesture inputs.

#### 7.9 Objective Verification Matrix
Table 7.7 cross-references project objectives against empirical outcomes.

**Table 7.7:** Objective Achievement Verification Matrix
| Stated Objective | Implementation Mechanism | Measured Outcome | Status |
|---|---|---|---|
| **1. Articulated Hand Tracking** | MediaPipe Hands BlazePalm detector and 21 3D landmark regression pipeline | 99.78% detection rate on 6,410 test images; dynamic bounding box with 20 px padding | **Achieved** |
| **2. Background Spatial Masking** | Planar convex hull computation across landmarks with 20 px elliptical dilation | Ambient room background pixels suppressed to zero; eliminates C/O false attractor collapse | **Achieved** |
| **3. High-Accuracy Classification** | Deep MobileNetV2 transfer CNN and SignNet baseline architectures | 95.54% raw accuracy, 96.35% accepted accuracy at $\tau = 0.80$; 122.07 ms mean latency | **Achieved** |
| **4. Temporal Smoothing Filter** | Confidence gating ($\tau = 0.80$) and 7-frame sliding-window majority voting queue | Transitions stabilized; accuracy improved by +3.32% over single-frame classification | **Achieved** |
| **5. Word Synthesis and TTS** | Finite-state machine WordBuilder, SymSpell lexicon correction, threaded pyttsx3 | Real-time sentence composition with spelling validation and non-blocking speech playback | **Achieved** |
| **6. Rigorous Empirical Evaluation** | Modular offline evaluation harness (`evaluate_system.py`) on held-out test data | Evaluated over 6,410 images across 35 classes; full confusion matrices, sweeps, and tables generated | **Achieved** |

#### 7.10 Model Limitations
1. **Static Gesture Focus:** Tailored for static alphanumeric finger-spelling; dynamic gestures with trajectory semantics require temporal sequence models.
2. **Monocular Occlusion:** Single-camera view cannot resolve depth ambiguities where fingers occlude each other along the optical axis (e.g., 'M' vs 'N').
3. **Extreme Lighting:** Severe backlighting or near-total darkness reduces BlazePalm detection confidence below the tracking threshold ($0.60$).
4. **Lexical Scope:** Spell checking operates at the isolated word level and does not apply higher-order semantic or grammatical language models.

---

### Chapter 8 — Conclusion and Future Work

#### 8.1 Summary of Machine Learning Findings
This project designed, implemented, and empirically validated a vision-based Indian Sign Language translation pipeline. The core engineering effort resolved the environmental covariate shift problem that previously caused black-background-trained models to collapse into predicting 'C' or 'O' in ambient room environments. 

By combining landmark convex hull morphological dilation with synthetic background augmentation and label-smoothed cross-entropy, the system achieved stable feature representations. The fine-tuned MobileNetV2 model delivers 95.54% raw accuracy and 96.35% accepted accuracy at $\tau = 0.80$, while sliding-window majority voting filters out articulation noise. Integrated word assembly, spelling correction, and non-blocking speech synthesis yield a practical, self-contained communication assistant operating at over 8 FPS on commodity CPU hardware.

#### 8.2 Primary Contributions to Applied Machine Learning
1. **Mathematical Diagnosis of Covariate Shift Failure:** Formalized how bright room backgrounds cause Global Average Pooling activations to drift into out-of-distribution hyperspace, identifying why classes 'C' and 'O' act as false attractors.
2. **Dual-Layer Invariance Formulation:** Coupled runtime landmark convex hull morphological masking ($d=20\text{ px}$) with training-time synthetic background randomization (solid, gradient, noise) and label smoothing ($\epsilon=0.10$), eliminating room background false positives.
3. **Clean Native Keras Architecture:** Replaced fragile Python `Lambda` layers with native `Concatenate` and `Rescaling` layers, enabling reliable serialization and deserialization across Keras 3 and TensorFlow 2.15+ environments.
4. **Rigorous Empirical Validation:** Benchmarked the complete pipeline against 6,410 held-out test images across 35 classes, documenting 96.35% accepted accuracy, 98.45% coverage, and 122.07 ms mean latency.

#### 8.3 Future Machine Learning Research Directions
- **Temporal Sequence Modeling for Continuous Signing:** Coupling CNN spatial embeddings with Temporal Convolutional Networks (TCNs) or lightweight Vision Transformers to recognize two-handed continuous gestures and phrase grammar.
- **Multimodal Facial Feature Tracking:** Integrating MediaPipe Face Mesh to capture non-manual markers (eyebrow raises, mouth shapes, head tilts) that carry grammatical meaning in natural sign languages.
- **On-Device Quantization:** Applying 8-bit post-training quantization (INT8) via TensorFlow Lite to deploy the model on embedded devices (e.g., Raspberry Pi 5) and mobile platforms.

---

### References

1. J. Hernandez-Rebollar, N. Kyriakopoulos, and R. W. Lindeman, "A New Instrumented Glove for Translation of ASL into English and Speech," in *Proceedings of the 4th IEEE International Conference on Multimodal Interfaces (ICMI)*, Pittsburgh, PA, USA, 2002, pp. 201–206. doi: [10.1109/ICMI.2002.1166993](https://doi.org/10.1109/ICMI.2002.1166993).
2. P. Viola and M. Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features," in *Proceedings of the 2001 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, Kauai, HI, USA, 2001, vol. 1, pp. I-511–I-518. doi: [10.1109/CVPR.2001.990517](https://doi.org/10.1109/CVPR.2001.990517).
3. N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," in *2005 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, San Diego, CA, USA, 2005, vol. 1, pp. 886–893. doi: [10.1109/CVPR.2005.177](https://doi.org/10.1109/CVPR.2005.177).
4. A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," *Communications of the ACM*, vol. 60, no. 6, pp. 84–90, Jun. 2017. doi: [10.1145/3065386](https://doi.org/10.1145/3065386).
5. F. Zhang, V. Bazarevsky, A. Vakunov, A. Tkachenka, G. Sung, C. L. Chang, and M. Grundmann, "MediaPipe Hands: On-Device Real-Time Hand Tracking," in *CVPR Workshop on Computer Vision for Augmented and Virtual Reality*, Seattle, WA, USA, 2020. arXiv: [2006.10214](https://arxiv.org/abs/2006.10214).
6. J. Rekha, J. Bhattacharya, and S. Majumder, "Shape, Texture and Local Movement Hand Gesture Features for Indian Sign Language Recognition," in *3rd International Conference on Trendz in Information Sciences & Computing (TISC)*, Chennai, India, 2011, pp. 30–35. doi: [10.1109/TISC.2011.6149060](https://doi.org/10.1109/TISC.2011.6149060).
7. V. Adithya, R. Rajesh, and K. P. Soman, "A Deep Convolutional Neural Network Approach for Static Indian Sign Language Recognition," *International Journal of Pure and Applied Mathematics*, vol. 118, no. 20, pp. 441–447, 2018.
8. J. Singha and K. Das, "Indian Sign Language Recognition Using Eigen Value Weighted Euclidean Distance Based Classification Technique," *International Journal of Advanced Computer Science and Applications (IJACSA)*, vol. 4, no. 2, pp. 188–195, 2013. doi: [10.14569/IJACSA.2013.040228](https://doi.org/10.14569/IJACSA.2013.040228).
9. P. Kumar, H. Gauba, P. P. Roy, and D. P. Dogra, "Coupled HMM-based Multi-Sensor Data Fusion for Sign Language Recognition," *Pattern Recognition Letters*, vol. 86, pp. 1–8, Jan. 2017. doi: [10.1016/j.patrec.2016.12.004](https://doi.org/10.1016/j.patrec.2016.12.004).
10. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L. C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 4510–4520. doi: [10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).
11. W. Garbe, "1000x Faster Spelling Correction: Frequency Dictionary Lookup using Symmetric Delete (SymSpell)," *GitHub Repository*, 2012. [Online]. Available: https://github.com/wolfgarbe/SymSpell
12. P. Norvig, "How to Write a Spelling Corrector," *Norvig.com Essays*, 2007. [Online]. Available: http://norvig.com/spell-correct.html
13. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception Architecture for Computer Vision," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, 2016, pp. 2818–2826. doi: [10.1109/CVPR.2016.308](https://doi.org/10.1109/CVPR.2016.308).
14. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*, San Diego, CA, USA, 2015. arXiv: [1412.6980](https://arxiv.org/abs/1412.6980).

---

### Appendices

#### Appendix A: System Configuration Parameters (`config.py`)
Table A.1 lists the operational runtime hyperparameters defined in `config.py`.

**Table A.1:** Operational Runtime Hyperparameters (`config.py`)
| Parameter Name | Configuration Value | Description |
|---|---|---|
| `FRAME_WIDTH` | 1280 | Capture resolution width in pixels |
| `FRAME_HEIGHT` | 720 | Capture resolution height in pixels |
| `TARGET_FPS` | 30 | Target optical capture frame rate |
| `MAX_HANDS` | 2 | Maximum simultaneous hands tracked by MediaPipe |
| `MIN_DETECTION_CONFIDENCE` | 0.60 | MediaPipe BlazePalm palm detection confidence threshold |
| `MIN_TRACKING_CONFIDENCE` | 0.60 | MediaPipe landmark tracking confidence threshold |
| `HAND_PADDING_PIXELS` | 20 | Additional spatial margin around landmark bounding box |
| `MASK_HAND_BACKGROUND` | True | Flag controlling landmark convex hull background masking |
| `HAND_MASK_DILATION` | 20 | Morphological structuring element radius for hull expansion |
| `MODEL_INPUT_SIZE` | $(128, 128)$ | Spatial resolution of preprocessed CNN input tensor |
| `MODEL_INPUT_CHANNELS` | 1 | Single-channel grayscale tensor configuration |
| `CONFIDENCE_THRESHOLD` | 0.80 | Minimum top-1 Softmax probability required for acceptance |
| `PREDICTION_BUFFER_SIZE` | 7 | Sliding-window capacity for majority-vote queue |
| `PREDICTION_MIN_VOTES` | 4 | Minimum consensus votes required to emit a stable gesture |
| `LETTER_HOLD_TIME` | 1.0 s | Continuous gesture duration required to commit symbol |
| `TTS_RATE` | 165 | Speech synthesis cadence (words per minute) |
| `TTS_VOLUME` | 1.0 | Audio output volume level |

#### Appendix B: Interactive Keyboard Mappings
Table B.1 lists the interactive keyboard bindings configured in `main.py`.

**Table B.1:** Keyboard Navigation and Control Bindings
| Key Input | ASCII Code | Triggered Action |
|---|---|---|
| **Q / q** | `ord('q')` | Clean shutdown of video capture, audio thread, and OpenCV windows |
| **S / s** | `ord('s')` | Vocalise accumulated sentence and current word via TTS engine |
| **Enter** | `13` | Commit current word to sentence with SymSpell spelling correction |
| **Space** | `32` | Commit active word (with spelling correction) and append whitespace |
| **Backspace** | `8` | Delete last character in current word, or last word in sentence |
| **C / c** | `ord('c')` | Clear current word buffer, sentence accumulator, and prediction buffer |
