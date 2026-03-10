import numpy as np
import pandas as pd


class TransformerEncoder:

    eps = 1e-6

    def __init__(self, dicionario, dim_modelo, dim_ff, num_camadas):
        self.dim_modelo = dim_modelo
        self.dim_ff = dim_ff
        self.num_camadas = num_camadas

        # embeddings
        self.dicionario = pd.DataFrame(
            list(dicionario.items()), columns=["palavra", "id"]
        ).set_index("palavra")
        self.tabela_embeddings = np.random.randn(len(self.dicionario), dim_modelo)

        self.camadas = [self.inicializar_camada() for _ in range(num_camadas)]

    # Pedi ajuda da IA para gerar os pesos e bias de cada camada, seguindo a estrutura do Transformer original
    def inicializar_camada(self):
        d, f = self.dim_modelo, self.dim_ff
        return {
            "WQ": np.random.randn(d, d) * 0.1,
            "WK": np.random.randn(d, d) * 0.1,
            "WV": np.random.randn(d, d) * 0.1,
            "gama1": np.ones(d),
            "beta1": np.zeros(d),
            "W1": np.random.randn(d, f) * 0.1,
            "b1": np.zeros(f),
            "W2": np.random.randn(f, d) * 0.1,
            "b2": np.zeros(d),
            "gama2": np.ones(d),
            "beta2": np.zeros(d),
        }

    # converte a frase em ids
    def tokenizar(self, frase):
        ids = [self.dicionario.loc[palavra, "id"] for palavra in frase]
        entrada = self.tabela_embeddings[ids]    
        entrada = entrada[np.newaxis, :, :] 
        return entrada

    # normaliza de 0 a 1
    def softmax(self, x):
        x_deslocado = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x_deslocado)
        soma_exp_x = np.sum(exp_x, axis=-1, keepdims=True)
        probabilidades = exp_x / soma_exp_x
        return probabilidades

    # calcula o mecanismo de atencao usando o K Q V
    def atencao_produto_escalar(self, Q, K, V):
        dk = Q.shape[-1]
        pontuacoes = Q @ K.swapaxes(-2, -1) / np.sqrt(dk)
        pesos = self.softmax(pontuacoes)
        return pesos @ V

    # normaliza os valores
    def normalizacao_camada(self, x, gama, beta):
        media = np.mean(x, axis=-1, keepdims=True)
        variancia = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - media) / np.sqrt(variancia + self.eps)
        return gama * x_norm + beta

    # funcao de ativacao que zera valores negativos
    def relu(self, x):
        return np.maximum(0, x)

    def rede_feedforward(self, x, W1, b1, W2, b2):
        oculta = self.relu(x @ W1 + b1)
        return oculta @ W2 + b2

    # executa o fluxo completo de uma camada
    def passar_pela_camada(self, x, camada):
        Q = x @ camada["WQ"]
        K = x @ camada["WK"]
        V = x @ camada["WV"]
        saida_atencao = self.atencao_produto_escalar(Q, K, V)

        apos_norm1 = self.normalizacao_camada(
            x + saida_atencao, camada["gama1"], camada["beta1"]
        )

        saida_ff = self.rede_feedforward(
            apos_norm1, camada["W1"], camada["b1"], camada["W2"], camada["b2"]
        )

        saida_final = self.normalizacao_camada(
            apos_norm1 + saida_ff, camada["gama2"], camada["beta2"]
        )

        return saida_final

    # passa a frase pelas 6 camadas do encoder e retorna a representacao contextualizada Z
    def forward(self, frase):
        entrada = self.tokenizar(frase)

        representacao = entrada.copy()
        for i, camada in enumerate(self.camadas):
            representacao = self.passar_pela_camada(representacao, camada)

        return representacao

