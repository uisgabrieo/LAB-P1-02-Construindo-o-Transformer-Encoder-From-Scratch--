import numpy as np
from encoder import TransformerEncoder

dicionario = {
    "atirei": 0, "o": 1, "pau": 2, "no": 3, "gato": 4,
    "mas": 5, "ele": 6, "nao": 7, "morreu": 8, "dona": 9, "Chica": 10,
}

frase = ["atirei", "o", "pau", "no", "gato"]

np.random.seed(42)

modelo = TransformerEncoder(dicionario=dicionario, dim_modelo=64, dim_ff=256, num_camadas=6)

print(f"Dicionario:\n{modelo.dicionario}\n")
print(f"Frase: {frase}\n")

Z = modelo.forward(frase)

print(f"\nVetor")
print(Z[0, 0, :8])
