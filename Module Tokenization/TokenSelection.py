import torch

probabilities = torch.tensor([0.50, 0.20, 0.70, 0.60, 0.05])
names = ["A", "B", "C", "D", "E"]

top_k_values, top_k_indices = torch.topk(probabilities, k=3)

sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
cumulative_probs = torch.cumsum(sorted_probs, dim=0)

cutoff_index = (cumulative_probs >= 1.30 - 1e-6).nonzero()[0].item()
selected_tokens = sorted_indices[:cutoff_index + 1]

print("Top-k values:", top_k_values)
print("Top-k tokens:", [names[i] for i in top_k_indices])
print("Sorted probabilities:", sorted_probs)
print("Cumulative probabilities:", cumulative_probs)
print("Top P Selected tokens:", [names[i] for i in selected_tokens])
print("Selected token probabilities:", probabilities[selected_tokens])