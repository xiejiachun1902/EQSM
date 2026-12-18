# Generation of $P_L$ and $P_G$

This guide illustrates the tensor transformations generating $P_L$ (local) and $P_G$ (global) observation probabilities in EQSM using a simplified example of shape $(C, T, V) = (8, 3, 2)$.

## Table of Contents

1. [Input Representation: `torch.complex64` Data Format](#1-input-representation-torchcomplex64-data-format)
2. [Generation of Local Observation Probability ($P_L$)](#2-generation-of-local-observation-probability-p_l)
   * [2.1 Partitioning $x_{\text{complex}}$ into Multiple Basis States](#21-partitioning-x_textcomplex-into-multiple-basis-states)
   * [2.2 From Basis State Probabilities to $P_L$](#22-from-basis-state-probabilities-to-p_l)
3. [Generation of Global Observation Probability ($P_G$)](#3-generation-of-global-observation-probability-p_g)

## 1. Input: `torch.complex64` Data Format


A torch.complex64 tensor $x_{\text{complex}}$ consists of two float32 tensors of identical shape storing the real and imaginary parts:
$$
x_{\text{complex}} = x_{\text{real}} + i \cdot x_{\text{imag}}
$$


![Figure 1: PyTorch complex64 tensor representation](./imgs/fig1.png)

*Figure 1: $x_{\text{complex}}$ with shape $(8, 3, 2)$ decomposed into $x_{\text{real}}$ and $x_{\text{imag}}$.*


## 2. Global Observation Probability ($P_G$)

In parallel, the **global observation probability** $P_G$ is generated directly from the full complex tensor $x_{\text{complex}}$, without going through the basis state partitioning step used for $P_L$.

![Figure 2: From x_complex to P_G](./imgs/fig2.png)

*Figure 2: Direct tensor transformation from $x_{\text{complex}}$ to the global observation probability $P_G$.*



## 3. Local Observation Probability ($P_L$)



### 3.1 Basis State Partitioning$x_{\text{complex}}$ is partitioned along its dimensions into multiple basis states (<!-- TODO: shape -->).


![Figure 3: Partitioning x_complex into multiple basis states](./imgs/fig3.png)

*Figure 3: Partitioning $x_{\text{complex}}$ into multiple basis states.*

The tensor transformation producing $P_L$ consists of two stages: partitioning $x_{\text{complex}}$ into multiple basis states, and transforming the resulting basis state probabilities into the local observation probability $P_L$.


### 3.2 From Basis States to $P_L$

![Figure 4: From basis state probabilities to P_L](./imgs/fig4.png)

*Figure 4 Transformation from basis state probabilities to $P_L$.*

