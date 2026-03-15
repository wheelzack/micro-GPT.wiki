# 🔬 Theory of the Atomic Engine

The **Sensora Labs Atomic Engine** is built on the principle of "First-Principles AI." Instead of using black-box libraries, we implement the fundamental calculus required for neural networks.

### 1. The Computational Graph
Every operation in our engine creates a directed acyclic graph (DAG). 
- **Nodes**: Represent `Tensor` objects (data and gradients).
- **Edges**: Represent the mathematical operations (+, @, ReLU).

### 2. Automatic Differentiation (Autograd)
We use **Reverse-Mode Autograd**. When `.backward()` is called, the engine performs a topological sort on the graph and applies the **Chain Rule** from the output back to the inputs.


### 3. Matrix Calculus
For our Transformer, the most critical operation is Matrix Multiplication ($C = A \cdot B$). The gradients are calculated as:
- $\frac{\partial L}{\partial A} = \text{grad} \cdot B^T$
- $\frac{\partial L}{\partial B} = A^T \cdot \text{grad}$

### 4. Why NumPy?
While pure Python handles scalars, NumPy allows for **vectorized operations**. This enables the Sensora Engine to process high-dimensional embeddings efficiently without the overhead of heavy frameworks like PyTorch.