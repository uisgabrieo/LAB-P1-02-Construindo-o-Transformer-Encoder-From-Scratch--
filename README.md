# Transformer Encoder: Implementação do Forward Pass

Implementação do **Encoder completo** do paper *"Attention Is All You Need"* (Vaswani et al., 2017), feita só com NumPy e Pandas — sem PyTorch nem TensorFlow.

Disciplina: Tópicos em Inteligência Artificial – 2026.1
Professor: Prof. Dimmy Magalhães — iCEV

## A fórmula da atenção

```
Attention(Q, K, V) = softmax((Q . K^T) / sqrt(d_k)) . V
```

**Q** (query), **K** (key) e **V** (value) são as três matrizes geradas a partir da entrada. O softmax é aplicado em cada linha de `(Q . K^T) / sqrt(d_k)`, transformando os valores em probabilidades (somam 1). Dividir por `sqrt(d_k)` evita que os valores fiquem muito grandes e prejudiquem o gradiente.

## Explicação do código

### `encoder.py`

O código é organizado em uma única classe `TransformerEncoder`.

**`__init__`** — Recebe o dicionário de palavras, as dimensões do modelo e o número de camadas. Monta o DataFrame com os IDs das palavras, cria a tabela de embeddings e inicializa a pilha de camadas.

**`inicializar_camada`** — Cria os pesos aleatórios de uma camada: WQ, WK, WV para a atenção; W1, b1, W2, b2 para o FFN; gama e beta para os dois LayerNorms.

**`tokenizar`** — Converte a frase em uma lista de IDs, busca os vetores de embedding correspondentes e adiciona a dimensão de batch, resultando em shape `(1, seq, d_model)`.

**`softmax`** — Subtrai o valor máximo de cada vetor antes de aplicar `exp` (evita overflow). Depois divide pelo somatório para obter probabilidades.

**`atencao_produto_escalar`** — Implementa a fórmula da atenção passo a passo: calcula as pontuações com `Q @ K^T`, escala por `sqrt(d_k)`, aplica softmax e multiplica por V.

**`normalizacao_camada`** — Calcula média e variância no último eixo (features) e normaliza o tensor. Usa `eps = 1e-6` para evitar divisão por zero.

**`relu`** — Zera os valores negativos com `np.maximum(0, x)`.

**`rede_feedforward`** — Aplica duas transformações lineares com ReLU no meio: expande de `d_model` para `d_ff` e depois contrai de volta para `d_model`.

**`_passar_pela_camada`** — Executa o fluxo completo de uma camada seguindo o paper:
1. Projeta Q, K, V e calcula a atenção
2. Soma com a entrada e normaliza (Add & Norm)
3. Passa pelo FFN
4. Soma com a entrada e normaliza novamente (Add & Norm)

**`forward`** — Tokeniza a frase e passa o tensor pelas 6 camadas sequencialmente, imprimindo o shape em cada etapa. Ao final valida que o shape de saída é igual ao de entrada.

## Como rodar

```bash
pip install numpy pandas
python main.py
```

A saída mostra o dicionário, a frase, o shape em cada camada e os primeiros valores do vetor Z contextualizado.

## Componentes implementados

- **Softmax** — com `np.exp` e subtração do máximo para estabilidade numérica
- **Scaled Dot-Product Attention** — `softmax(Q K^T / sqrt(d_k)) V`
- **LayerNorm** — normalização no eixo de features com gama e beta
- **ReLU** — `np.maximum(0, x)`
- **Feed-Forward Network** — duas transformações lineares com ReLU
- **Conexões Residuais** — `LayerNorm(x + Sublayer(x))`
- **Encoder Stack** — 6 camadas idênticas empilhadas sequencialmente

## Hiperparâmetros

| Parâmetro    | Valor usado | Paper original |
|--------------|-------------|----------------|
| `dim_modelo` | 64          | 512            |
| `dim_ff`     | 256         | 2048           |
| `num_camadas`| 6           | 6              |

## Arquivos

| Arquivo       | O que tem |
|---------------|-----------|
| `encoder.py`  | Classe `TransformerEncoder` com toda a implementação |
| `main.py`     | Chama a classe e executa o modelo |
| `README.md`   | Documentação do projeto |

## Referências

- Vaswani et al., *"Attention Is All You Need"*, NeurIPS 2017.
- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
- [LayerNorm explicado](https://leimao.github.io/blog/Layer-Normalization/)

*(Consultei o Claude pontualmente para tirar dúvidas de sintaxe do NumPy, como o uso de `swapaxes` e `keepdims`, e para entender melhor a estrutura de algumas funções e a lógica por trás delas.)*
