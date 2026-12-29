import torch

A = torch.tensor([[3., 2., 2.], [2., 3., -2.]])
U, S, Vh = torch.linalg.svd(A)                          # default full_matrices=True
print(U.shape, S, Vh.shape)                             # Vh (3, 3): baris = vektor singular kanan
U, S, Vh = torch.linalg.svd(A, full_matrices=False)     # reduced
print(Vh.shape)
k = 1
A1 = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]              # aproksimasi rank-1 terbaik
print(A1)
print(torch.linalg.norm(A - A1), torch.sqrt((S[k:] ** 2).sum()))   # Eckart-Young
print((S[:k] ** 2).sum() / (S ** 2).sum())              # energi yang ditangkap
print(U.T @ U)                                          # kolom U ortonormal
