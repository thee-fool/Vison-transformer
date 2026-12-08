# Vision Transformer (ViT) on MNIST: the maths, step by step

This repository implements the Vision Transformer from

> Dosovitskiy et al., **"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"**, ICLR 2021 ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)).

It trains a small ViT from scratch on MNIST in [visontf.ipynb](visontf.ipynb). This README goes through every equation in the paper and points to the line of code that computes it, with the actual tensor shapes from this notebook.

---

## Contents

1. [Notation and configuration](#1-notation-and-configuration)
2. [The whole model in four equations](#2-the-whole-model-in-four-equations)
3. [Turning an image into patches](#3-turning-an-image-into-patches)
4. [Patch embedding: the linear projection E](#4-patch-embedding-the-linear-projection-e)
5. [Class token and position embeddings](#5-class-token-and-position-embeddings)
6. [The Transformer encoder block](#6-the-transformer-encoder-block)
7. [Classification head](#7-classification-head)
8. [Loss and optimisation](#8-loss-and-optimisation)
9. [Shape walkthrough](#9-shape-walkthrough)
10. [Parameter count](#10-parameter-count)
11. [Inductive bias: why ViT needs lots of data](#11-inductive-bias-why-vit-needs-lots-of-data)
12. [Differences from the paper](#12-differences-from-the-paper)
13. [Running the notebook](#13-running-the-notebook)

---

## 1. Notation and configuration

| Symbol | Meaning | Paper (ViT-Base/16) | This code | Variable in notebook |
|---|---|---|---|---|
| $H, W$ | image height, width | 224, 224 | 28, 28 | `img_size` |
| $C$ | channels | 3 (RGB) | 1 (grayscale) | `num_channels` |
| $P$ | patch side length | 16 | 7 | `patch_size` |
| $N = HW/P^2$ | number of patches | 196 | **16** | `num_patches` |
| $D$ | embedding (hidden) size | 768 | 64 | `embedding_dim` |
| $L$ | number of encoder blocks | 12 | 4 | `transformer_blocks` |
| $k$ | attention heads | 12 | 4 | `attention_heads` |
| $D_h = D/k$ | size of each head | 64 | 16 | (computed inside `nn.MultiheadAttention`) |
| $D_{mlp}$ | MLP hidden size | 3072 ($=4D$) | 128 ($=2D$) | `mlp_hidden_node` |
| $K$ | number of classes | 1000 (ImageNet) | 10 | `num_classes` |
| $B$ | batch size | 4096 | 64 | `batch_size` |

In all the shapes below, the first dimension is the batch $B = 64$. The paper writes its equations for a single image, so in the maths the batch dimension is left out.

---

## 2. The whole model in four equations

Section 3.1 of the paper describes the entire forward pass in four lines:

$$
\begin{aligned}
\mathbf{z}_0 &= [\mathbf{x}_\text{class};\ \mathbf{x}_p^1\mathbf{E};\ \mathbf{x}_p^2\mathbf{E};\ \cdots;\ \mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{pos},
&& \mathbf{E}\in\mathbb{R}^{(P^2 C)\times D},\ \mathbf{E}_{pos}\in\mathbb{R}^{(N+1)\times D} && (1)\\
\mathbf{z}'_\ell &= \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}, && \ell = 1\ldots L && (2)\\
\mathbf{z}_\ell &= \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell, && \ell = 1\ldots L && (3)\\
\mathbf{y} &= \mathrm{LN}(\mathbf{z}_L^0) && && (4)
\end{aligned}
$$

| Equation | What it does | Where it is in the code |
|---|---|---|
| (1) | patches → vectors, add class token and positions | `PatchEmbedding` + first lines of `VisionTransformer.forward` |
| (2) | attention sub-layer with residual | first half of `TransformerEncoder.forward` |
| (3) | MLP sub-layer with residual | second half of `TransformerEncoder.forward` |
| (4) | normalise the class token output | `x[:, 0]` + `MLPHead.layer_norm` |

Appendix A of the paper defines the attention itself (Eqs. 5–8, covered in [section 6.2](#62-self-attention-appendix-a-eqs-57)).

---

## 3. Turning an image into patches

The image $\mathbf{x}\in\mathbb{R}^{H\times W\times C}$ is cut into non-overlapping $P\times P$ squares. Each square is flattened into one row vector:

$$
\mathbf{x}\in\mathbb{R}^{H\times W\times C}\ \longrightarrow\ \mathbf{x}_p\in\mathbb{R}^{N\times(P^2\cdot C)},\qquad N=\frac{HW}{P^2}
$$

For MNIST:

$$
N = \frac{28\cdot 28}{7^2} = \frac{784}{49} = 16 \text{ patches},\qquad P^2 C = 49\cdot 1 = 49 \text{ pixels per patch}
$$

```python
num_patches = (img_size // patch_size) ** 2   # 16
```

The 16 patches form a $4\times4$ grid. The image becomes a sequence of 16 "words", each made of 49 pixel values.

> **Why patch size matters:** the cost of attention grows with $N^2$ (see [6.2](#62-self-attention-appendix-a-eqs-57)), and $N$ grows with $1/P^2$. Halving $P$ makes $N$ four times larger, so the attention matrix gets $4^2 = 16$ times larger. The paper (Section 4.1) notes that *"the Transformer's sequence length is inversely proportional to the square of the patch size, thus models with smaller patch size are computationally more expensive."*

---

## 4. Patch embedding: the linear projection E

Each flattened patch is multiplied by one shared, learnable matrix $\mathbf{E}$:

$$
\mathbf{x}_p^i\,\mathbf{E}\ \in\mathbb{R}^{D},\qquad \mathbf{E}\in\mathbb{R}^{(P^2C)\times D} = \mathbb{R}^{49\times 64}
$$

The code does this with a convolution instead of a matrix multiply:

```python
self.patch_embed = nn.Conv2d(num_channels, embedding_dim, kernel_size=patch_size, stride=patch_size)

def forward(self, x):            # x: (64, 1, 28, 28)
    x = self.patch_embed(x)      #    (64, 64, 4, 4)
    x = x.flatten(2)             #    (64, 64, 16)
    x = x.transpose(1, 2)        #    (64, 16, 64)   = (batch, N, D)
    return x
```

### Why a Conv2d is exactly the linear projection E

A 2D convolution with weights $W\in\mathbb{R}^{D\times C\times P\times P}$, bias $b\in\mathbb{R}^D$ and **stride equal to kernel size** computes, for output channel $d$ at grid position $(r, c)$:

$$
y_{d,r,c} = b_d + \sum_{ch=1}^{C}\sum_{i=0}^{P-1}\sum_{j=0}^{P-1} W_{d,ch,i,j}\ \cdot\ x_{ch,\ rP+i,\ cP+j}
$$

Because the stride equals the kernel size, the windows tile the image with no overlap. Window $(r,c)$ is exactly patch number $n = 4r + c$. The triple sum is a dot product between the flattened patch and the flattened filter $d$:

$$
y_{d,r,c} = \big(\mathbf{x}_p^{n}\cdot \mathbf{w}_d\big) + b_d
\quad\Longrightarrow\quad
\mathbf{y}^{n} = \mathbf{x}_p^{n}\,\mathbf{E} + \mathbf{b},\qquad \mathbf{E} = \mathrm{reshape}(W,\ D\times P^2C)^\top
$$

So the Conv2d **is** Eq. (1)'s $\mathbf{x}_p\mathbf{E}$, plus a bias. The paper's equation has no bias, but a constant bias vector added to every patch can be absorbed into $\mathbf{E}_{pos}$, so it makes no difference. I checked numerically that `PatchEmbedding(x)` equals `unfold(x) @ E + b` for this model.

`flatten(2)` turns the $4\times4$ grid into a list of 16 in row-major order ($n = 4r+c$). `transpose(1,2)` puts the sequence dimension before the feature dimension, giving the $(N, D)$ layout the Transformer expects.

**Parameters:** $49\cdot64 + 64 = 3{,}200$.

---

## 5. Class token and position embeddings

The rest of Eq. (1):

$$
\mathbf{z}_0 = [\mathbf{x}_\text{class};\ \mathbf{x}_p^1\mathbf{E};\ \cdots;\ \mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{pos}\ \in\mathbb{R}^{(N+1)\times D} = \mathbb{R}^{17\times 64}
$$

```python
self.class_token         = nn.Parameter(torch.randn(1, 1, embedding_dim))                 # x_class
self.positonal_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embedding_dim))   # E_pos

cls_token = self.class_token.expand(x.size(0), -1, -1)   # (64, 1, 64)  same token for every image
x = torch.cat((cls_token, x), dim=1)                     # (64, 17, 64) prepend -> position 0
x = x + self.positonal_embedding                         # (1, 17, 64) broadcasts over the batch
```

### 5.1 The class token $\mathbf{x}_\text{class}$

This idea comes from BERT's `[CLS]` token. A learnable vector with no image content of its own is placed at position 0. As it goes through the encoder, attention lets it gather information from every patch. Its final state $\mathbf{z}_L^0$ (row 0 after the last block) is used as **the representation of the whole image** in Eq. (4).

An alternative would be to average all 16 patch outputs. The paper uses the class token so that the model matches the standard NLP Transformer.

**Parameters:** $64$.

### 5.2 Position embeddings $\mathbf{E}_{pos}$: why they are needed

Self-attention on its own **has no notion of order**. Formally, it is *permutation-equivariant*. Let $\Pi$ be any permutation matrix that shuffles the rows (tokens) of $\mathbf{z}$. Then $q, k, v$ are shuffled the same way, $\Pi q,\ \Pi k,\ \Pi v$, and

$$
\mathrm{softmax}\!\Big(\tfrac{(\Pi q)(\Pi k)^\top}{\sqrt{D_h}}\Big)(\Pi v)
= \mathrm{softmax}\!\Big(\Pi\,\tfrac{qk^\top}{\sqrt{D_h}}\,\Pi^\top\Big)\Pi v
= \Pi\, A\, \Pi^\top \Pi\, v
= \Pi\,(A v)
$$

(the row-wise softmax commutes with shuffling rows and columns together, and $\Pi^\top\Pi = I$).

So **shuffling the patches only shuffles the output**: the model cannot tell where a patch came from. Adding a different learned vector to each position breaks this symmetry. Token $n$ then carries both *what* is in the patch and *where* the patch is:

$$
\mathbf{z}_0^n = \underbrace{\mathbf{x}_p^n\mathbf{E}}_{\text{content}} + \underbrace{\mathbf{E}_{pos}^n}_{\text{position}}
$$

The paper uses plain **learnable 1D** embeddings (one vector per index $0\ldots N$). They report that 2D-aware variants gave no significant gain (Appendix D.4), because the model learns the 2D grid structure by itself.

**Parameters:** $17\times64 = 1{,}088$.

---

## 6. The Transformer encoder block

Eqs. (2) and (3) are one encoder block. The paper uses the **pre-norm** layout: LayerNorm is applied *before* each sub-layer, and the residual is added *after* it.

```python
def forward(self, x):                        # x = z_{l-1}           (64, 17, 64)
    residual = x
    x = self.layer_norm1(x)                  # LN(z_{l-1})
    x = self.multihead_attention(x, x, x)[0] # MSA(LN(z_{l-1}))
    x = x + residual                         # z'_l          Eq. (2)
    residual2 = x
    x = self.layer_norm2(x)                  # LN(z'_l)
    x = self.MLP(x)                          # MLP(LN(z'_l))
    x = x + residual2                        # z_l           Eq. (3)
    return x                                 #                       (64, 17, 64)
```

The four blocks are chained with `nn.Sequential`, which computes the composition $\mathbf{z}_L = f_L\circ\cdots\circ f_2\circ f_1(\mathbf{z}_0)$:

```python
self.transformer_blocks = nn.Sequential(*[TransformerEncoder() for _ in range(transformer_blocks)])
```

> `nn.ModuleList` would only *store* the blocks. It has no `forward`, so calling it raises `NotImplementedError`. `nn.Sequential` actually runs them in order.

### 6.1 Layer normalisation (LN)

For a single token vector $\mathbf{x}\in\mathbb{R}^D$:

$$
\mu = \frac1D\sum_{i=1}^{D}x_i,\qquad
\sigma^2 = \frac1D\sum_{i=1}^{D}(x_i-\mu)^2,\qquad
\mathrm{LN}(\mathbf{x}) = \boldsymbol\gamma\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}} + \boldsymbol\beta
$$

- The statistics are computed **per token, over its 64 features**. Unlike BatchNorm, LN does not depend on the other images in the batch or on the other tokens.
- $\boldsymbol\gamma,\boldsymbol\beta\in\mathbb{R}^{64}$ are learned (scale and shift), so each LN has $128$ parameters. PyTorch uses $\epsilon = 10^{-5}$.
- Purpose: keep the activations at a stable scale at the input of each sub-layer, which makes deep stacks trainable.

```python
self.layer_norm1 = nn.LayerNorm(embedding_dim)
```

### 6.2 Self-attention (Appendix A, Eqs. 5–7)

Appendix A writes the sequence as $\mathbf{z}\in\mathbb{R}^{N\times D}$, where $N$ is the sequence length. In this code the sequence length is $N+1 = 17$, because of the class token. For **one head**:

$$
[\mathbf{q},\mathbf{k},\mathbf{v}] = \mathbf{z}\,\mathbf{U}_{qkv},\qquad \mathbf{U}_{qkv}\in\mathbb{R}^{D\times 3D_h} \tag{5}
$$

$$
A = \mathrm{softmax}\!\left(\frac{\mathbf{q}\mathbf{k}^\top}{\sqrt{D_h}}\right),\qquad A\in\mathbb{R}^{17\times 17} \tag{6}
$$

$$
\mathrm{SA}(\mathbf{z}) = A\,\mathbf{v} \tag{7}
$$

With this code's numbers: $\mathbf{q},\mathbf{k},\mathbf{v}\in\mathbb{R}^{17\times16}$, $\mathbf{q}\mathbf{k}^\top\in\mathbb{R}^{17\times17}$, $\mathrm{SA}(\mathbf{z})\in\mathbb{R}^{17\times16}$.

**What each step means:**

- **Query** $\mathbf{q}^i$: "what is token $i$ looking for?" **Key** $\mathbf{k}^j$: "what does token $j$ contain?" **Value** $\mathbf{v}^j$: "what does token $j$ pass on if it is chosen?"
- $(\mathbf{q}\mathbf{k}^\top)_{ij} = \mathbf{q}^i\cdot\mathbf{k}^j$ measures how similar query $i$ is to key $j$.
- The softmax is taken **along each row**:
  $$A_{ij} = \frac{\exp(s_{ij})}{\sum_{m=1}^{17}\exp(s_{im})},\qquad s_{ij} = \frac{\mathbf{q}^i\cdot\mathbf{k}^j}{\sqrt{D_h}}$$
  so every row of $A$ is non-negative and sums to 1. Row $i$ is a probability distribution over which tokens token $i$ attends to.
- The output for token $i$ is a **weighted average of all value vectors**:
  $$\mathrm{SA}(\mathbf{z})^i = \sum_{j=1}^{17} A_{ij}\,\mathbf{v}^j$$
  This is the only place in the model where tokens exchange information. It is *global*: from the very first layer, patch 0 can attend to patch 15 on the opposite corner of the image.

#### Why divide by $\sqrt{D_h}$?

Assume the components of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1. Their dot product is a sum of $D_h$ such products:

$$
\mathbf{q}\cdot\mathbf{k} = \sum_{m=1}^{D_h} q_m k_m,\qquad
\mathbb{E}[\mathbf{q}\cdot\mathbf{k}] = 0,\qquad
\mathrm{Var}[\mathbf{q}\cdot\mathbf{k}] = \sum_{m=1}^{D_h}\mathrm{Var}[q_m k_m] = D_h
$$

So the scores have standard deviation $\sqrt{D_h}$. Large scores push the softmax towards a one-hot vector, where its gradient is almost zero and learning stalls. Dividing by $\sqrt{D_h}$ brings the variance back to 1:

$$
\mathrm{Var}\!\left[\frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{D_h}}\right] = \frac{D_h}{D_h} = 1
$$

Here $D_h = 16$, so the scores are divided by $4$.

### 6.3 Multi-head self-attention (Appendix A, Eq. 8)

Instead of one attention with width $D$, run $k$ attentions ("heads") in parallel, each with width $D_h = D/k$, then concatenate and project:

$$
\mathrm{MSA}(\mathbf{z}) = [\mathrm{SA}_1(\mathbf{z});\ \mathrm{SA}_2(\mathbf{z});\ \cdots;\ \mathrm{SA}_k(\mathbf{z})]\ \mathbf{U}_{msa},\qquad \mathbf{U}_{msa}\in\mathbb{R}^{k\cdot D_h\times D} \tag{8}
$$

Here $k = 4$ heads of $D_h = 64/4 = 16$, so the concatenation is $4\cdot16 = 64$ wide and $\mathbf{U}_{msa}\in\mathbb{R}^{64\times64}$.

- **Why several heads?** Each head has its own $\mathbf{U}_{qkv}$, so each can learn a different attention pattern. For example, one head might look at neighbouring patches while another looks at patches containing strokes.
- **Why $D_h = D/k$?** The paper says this keeps *"compute and number of parameters constant when changing $k$."* Four 16-wide heads cost the same as one 64-wide head.

**How this maps to PyTorch's `nn.MultiheadAttention`:**

```python
self.multihead_attention = nn.MultiheadAttention(embedding_dim, attention_heads, batch_first=True)
x = self.multihead_attention(x, x, x)[0]     # query = key = value = x  ->  *self*-attention
```

| Paper | PyTorch parameter | Shape |
|---|---|---|
| $\mathbf{U}_{qkv}$ for all $k$ heads, stacked | `in_proj_weight` (+ `in_proj_bias`) | $(3D, D) = (192, 64)$ |
| $\mathbf{U}_{msa}$ | `out_proj.weight` (+ `out_proj.bias`) | $(D, D) = (64, 64)$ |

`in_proj_weight` holds $W_Q, W_K, W_V$, each $64\times64$. Inside, each 64-wide result is reshaped into $4$ heads $\times\ 16$. The heads then run Eqs. 5–7 independently, are concatenated back to 64, and pass through `out_proj` (Eq. 8). `[0]` takes the output. `[1]` would be the attention weights $A$, averaged over heads.

`batch_first=True` is important. Without it, PyTorch assumes the shape is `(sequence, batch, features)`. It would then read the batch of 64 images as the sequence, so attention would mix *different images* instead of the 17 tokens of one image.

**Parameters:** $3D^2 + 3D + D^2 + D = 4D^2+4D = 16{,}640$.

**Cost:** the attention matrix $A$ has $(N+1)^2$ entries per head, so attention costs $O(N^2 D)$. Here that is $17^2 = 289$ entries per head. For ViT-B/16 at 224 px it is $197^2 \approx 38{,}800$.

### 6.4 Residual connections (Eqs. 2 and 3)

$$
\mathbf{z}'_\ell = \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}
$$

Each sub-layer only learns a *correction* that is added to its input. The gradient shows why this helps:

$$
\frac{\partial \mathbf{z}'_\ell}{\partial \mathbf{z}_{\ell-1}} = I + \frac{\partial\,\mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1}))}{\partial \mathbf{z}_{\ell-1}}
$$

The identity term $I$ gives the gradient a direct path from the loss back to $\mathbf{z}_0$ through every block, so it does not vanish as the network gets deeper.

### 6.5 The MLP block (Eq. 3)

*"The MLP contains two layers with a GELU non-linearity"* (paper, Section 3.1):

$$
\mathrm{MLP}(\mathbf{x}) = \mathrm{GELU}(\mathbf{x}W_1 + \mathbf{b}_1)\,W_2 + \mathbf{b}_2,\qquad
W_1\in\mathbb{R}^{D\times D_{mlp}},\ W_2\in\mathbb{R}^{D_{mlp}\times D}
$$

```python
self.MLP = nn.Sequential(
    nn.Linear(embedding_dim, mlp_hidden_node),   # 64 -> 128   (W1, b1)
    nn.GELU(),
    nn.Linear(mlp_hidden_node, embedding_dim)    # 128 -> 64   (W2, b2)
)
```

- The MLP is applied **to each token independently**, with the same weights for all 17 tokens. The two sub-layers split the work: **attention mixes information across tokens, and the MLP mixes information across features** within each token.
- **GELU** (Gaussian Error Linear Unit):
  $$\mathrm{GELU}(x) = x\,\Phi(x) = \frac{x}{2}\left[1+\mathrm{erf}\!\left(\frac{x}{\sqrt2}\right)\right]$$
  where $\Phi$ is the standard normal CDF. It works like a smooth ReLU: the input is scaled by the probability that a standard normal value is below it. `nn.GELU()` uses this exact erf form by default.
- The paper uses $D_{mlp} = 4D$. This code uses $2D = 128$ to keep the model small.

**Parameters:** $(64\cdot128+128) + (128\cdot64+64) = 16{,}576$.

---

## 7. Classification head

Eq. (4) takes the class token from the last block and normalises it:

$$
\mathbf{y} = \mathrm{LN}(\mathbf{z}_L^0)\in\mathbb{R}^{D}
$$

A linear layer then produces one score (logit) per class:

$$
\mathbf{s} = \mathbf{y}\,W_\text{head} + \mathbf{b}_\text{head},\qquad W_\text{head}\in\mathbb{R}^{D\times K} = \mathbb{R}^{64\times10}
$$

```python
x = x[:, 0]                 # z_L^0: the class token         (64, 64)
x = self.mlp_head(x)        # LayerNorm -> Linear(64, 10)    (64, 10)
```

The paper uses an MLP with one hidden layer during pre-training and *"a single linear layer at fine-tuning time"* (Section 3.1). This code uses a single linear layer, which matches the fine-tuning head.

**Parameters:** $128 + (64\cdot10 + 10) = 778$.

---

## 8. Loss and optimisation

### Cross-entropy

Softmax turns the logits $\mathbf{s}\in\mathbb{R}^{10}$ into probabilities, and the loss is the negative log-probability of the correct digit $t$:

$$
p_c = \frac{e^{s_c}}{\sum_{j=1}^{10}e^{s_j}},\qquad
\mathcal{L} = -\log p_t,\qquad
\mathcal{L}_\text{batch} = \frac1B\sum_{b=1}^{B}-\log p^{(b)}_{t_b}
$$

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(output, target)
```

`nn.CrossEntropyLoss` takes **raw logits** and applies log-softmax internally, in a numerically stable way. That is why `MLPHead` has no softmax at the end. The gradient with respect to the logits is simple:

$$
\frac{\partial\mathcal{L}}{\partial s_c} = p_c - \mathbb{1}[c = t]
$$

It pushes the score of the correct class up and all the other scores down, each in proportion to how confident the model was. `loss.backward()` sends this gradient back through the head, all four blocks, $\mathbf{E}_{pos}$, $\mathbf{x}_\text{class}$ and $\mathbf{E}$.

Accuracy uses $\hat{c} = \arg\max_c s_c$ (`output.argmax(dim=1)`).

### Adam

```python
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)   # lr = 1e-3
```

For each parameter $\theta$ with gradient $g_t$ at step $t$:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\,g_t && \text{(running mean of gradients)}\\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2 && \text{(running mean of squared gradients)}\\
\hat m_t &= \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t} && \text{(bias correction)}\\
\theta_t &= \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}
$$

PyTorch's defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$ are the same values the paper uses (Section 4.1). For large-scale pre-training, the paper also uses batch size 4096, weight decay 0.1, and linear learning-rate warm-up and decay. For fine-tuning it uses SGD with momentum 0.9.

---

## 9. Shape walkthrough

Here is one training batch traced through the model. These shapes were checked by running the model:

| Step | Operation | Maths | Shape |
|---|---|---|---|
| input | MNIST batch | $\mathbf{x}$ | `(64, 1, 28, 28)` |
| patch embed | `Conv2d(1, 64, k=7, s=7)` | $\mathbf{x}_p\mathbf{E}+\mathbf{b}$ on a grid | `(64, 64, 4, 4)` |
| | `flatten(2)` | grid → sequence | `(64, 64, 16)` |
| | `transpose(1, 2)` | $(N, D)$ layout | `(64, 16, 64)` |
| class token | `cat(cls, x)` | $[\mathbf{x}_\text{class}; \ldots]$ | `(64, 17, 64)` |
| positions | `+ positonal_embedding` | $+\mathbf{E}_{pos}$ → $\mathbf{z}_0$ | `(64, 17, 64)` |
| encoder ×4 | Eqs. (2), (3) | $\mathbf{z}_1,\ldots,\mathbf{z}_4$ | `(64, 17, 64)` |
| ↳ inside attention | per head $\mathbf{q},\mathbf{k},\mathbf{v}$ | Eq. (5) | `(64, 4, 17, 16)` |
| ↳ inside attention | attention matrix $A$ | Eq. (6) | `(64, 4, 17, 17)` |
| ↳ inside MLP | hidden layer | $\mathrm{GELU}(\mathbf{x}W_1+\mathbf{b}_1)$ | `(64, 17, 128)` |
| select | `x[:, 0]` | $\mathbf{z}_L^0$ | `(64, 64)` |
| head | LayerNorm + Linear | Eq. (4), logits $\mathbf{s}$ | `(64, 10)` |

---

## 10. Parameter count

| Component | Formula | Count |
|---|---|---|
| Patch embedding $\mathbf{E}$ (+ bias) | $P^2C\cdot D + D$ | 3,200 |
| Class token $\mathbf{x}_\text{class}$ | $D$ | 64 |
| Position embeddings $\mathbf{E}_{pos}$ | $(N+1)\cdot D$ | 1,088 |
| **One encoder block** | | **33,472** |
| ↳ 2 × LayerNorm | $2\cdot 2D$ | 256 |
| ↳ MSA ($\mathbf{U}_{qkv}$, $\mathbf{U}_{msa}$ + biases) | $4D^2 + 4D$ | 16,640 |
| ↳ MLP | $2D\,D_{mlp} + D_{mlp} + D$ | 16,576 |
| 4 encoder blocks | $4 \times 33{,}472$ | 133,888 |
| Head (LayerNorm + Linear) | $2D + DK + K$ | 778 |
| **Total** | | **139,018** |

For comparison, ViT-Base has about 86M parameters (paper, Table 1), roughly 600 times more. Almost all of the parameters are in the encoder blocks, because each block costs about $4D^2 + 2D\,D_{mlp}$, which grows with the square of $D$.

---

## 11. Inductive bias: why ViT needs lots of data

The paper (Section 3.1, *"Inductive bias"*) makes a key point:

> In CNNs, locality, two-dimensional neighborhood structure, and translation equivariance are baked into each layer throughout the whole model. In ViT, only MLP layers are local and translationally equivariant, while the self-attention layers are global.

You can see this in the maths above:

- **Locality:** a CNN's $3\times3$ kernel can only see neighbouring pixels. Attention in Eq. (6) weights *all* 17 tokens from the first layer onward, so nothing forces it to focus on nearby patches.
- **2D structure:** the model only uses the 2D layout of the image when it cuts the patches. $\mathbf{E}_{pos}$ starts as random noise (`torch.randn`), so the fact that patch 5 sits below patch 1 has to be **learned from data**.
- **Translation equivariance:** the same $\mathbf{E}$ and MLP are applied to every patch, but $\mathbf{E}_{pos}$ is different at every position. Moving a digit therefore changes the input in a way the model must learn to handle.

Because ViT builds in fewer assumptions about images, it has to learn them from data. The paper shows that ViT performs worse than ResNets when trained on ImageNet-1k alone, but better when pre-trained on ImageNet-21k or JFT-300M. MNIST is small but very simple (centred digits with clean backgrounds), so this tiny ViT can still learn it from scratch.

---

## 12. Differences from the paper

| Aspect | Paper | This notebook |
|---|---|---|
| Size | ViT-B: $D=768$, $L=12$, $k=12$, $D_{mlp}=3072$ | $D=64$, $L=4$, $k=4$, $D_{mlp}=128$ |
| Patches | $16\times16$ on $224\times224$ RGB → 196 | $7\times7$ on $28\times28$ grayscale → 16 |
| MLP ratio | $D_{mlp} = 4D$ | $D_{mlp} = 2D$ |
| Training | pre-train on a large dataset, then fine-tune | train from scratch on MNIST |
| Regularisation | dropout after every dense layer (when used), weight decay, warm-up + LR decay | none; constant LR $10^{-3}$ |
| Head | MLP at pre-training, linear at fine-tuning | LayerNorm + single linear layer |
| Higher-res fine-tuning | 2D interpolation of $\mathbf{E}_{pos}$ | not used (fixed 28×28 input) |

The architecture itself, meaning Eqs. (1)–(8), is the same as the paper's.

---

## 13. Running the notebook

```bash
pip install torch torchvision matplotlib
```

Open [visontf.ipynb](visontf.ipynb) and run all cells in order. MNIST is downloaded to `./data` on the first run. Training runs on a CUDA GPU if one is available, and otherwise on the CPU.

---

### References

- A. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. Original Transformer and scaled dot-product attention.
- J. Devlin et al., *BERT*, NAACL 2019. Origin of the `[CLS]` token.
- D. Hendrycks & K. Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016.
- D. Kingma & J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015.
