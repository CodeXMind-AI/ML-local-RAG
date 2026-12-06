# Graph Neural Networks and Message Passing

## Why Grids and Sequences Do Not Cover Graphs
CNNs assume regular Euclidean grids with fixed neighborhood sizes, while Transformers operate on sets or sequences. Many domains—molecular structures, citation networks, social graphs, and knowledge graphs—form arbitrary **non-Euclidean graphs** $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with varying node degrees and no canonical node ordering.

## Permutation Invariance and Equivariance
Because graph nodes have no intrinsic order, permuting node indices via a permutation matrix $P$ must not alter predictions arbitrarily:
- **Node-level tasks (Equivariance):** $f(P X, P A P^\top) = P f(X, A)$ — permuting input nodes permutes output node embeddings identically.
- **Graph-level tasks (Invariance):** $f(P X, P A P^\top) = f(X, A)$ — global graph predictions remain completely unchanged under node reordering.

## Message Passing Neural Network (MPNN) Framework
Modern GNNs update each node $v$'s hidden representation $h_v^{(l)}$ across $L$ layers by aggregating information from its local neighborhood $\mathcal{N}(v)$:
1. **Message computation:** $m_{uv}^{(l)} = \psi^{(l)}\big(h_v^{(l)}, h_u^{(l)}, e_{uv}\big)$ for each neighbor $u \in \mathcal{N}(v)$.
2. **Permutation-invariant aggregation:** $M_v^{(l)} = \bigoplus_{u \in \mathcal{N}(v)} m_{uv}^{(l)}$ using symmetric operators like **sum**, **mean**, or **max**.
3. **Node update:** $h_v^{(l+1)} = \phi^{(l)}\big(h_v^{(l)}, M_v^{(l)}\big)$.

After $L$ message-passing layers, each node's representation captures structural and feature information from its **$L$-hop neighborhood**.

## Core GNN Architectures and Failure Modes
- **Graph Convolutional Networks (GCN):** Applies symmetric degree-normalized neighborhood averaging $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} H^{(l)} W^{(l)}$.
- **Graph Attention Networks (GAT):** Learns anisotropic attention weights $\alpha_{uv}$ over neighbors so nodes weigh more informative neighbors higher.
- **Graph Isomorphism Network (GIN):** Uses **sum** aggregation followed by an MLP, achieving maximal expressive power among 1-hop message-passing GNNs (matching the 1-Weisfeiler–Lehman graph isomorphism test).
- **Over-smoothing and Over-squashing:** Stacking too many GNN layers causes node embeddings across connected components to converge toward identical vectors (**over-smoothing**), while compressing exponentially growing $L$-hop neighborhoods into fixed-size vectors creates information bottlenecks (**over-squashing**).