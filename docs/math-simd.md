# Formulação Matemática dos Cálculos Vetoriais e SIMD

Especificação matemática formal dos algoritmos de similaridade, normalização,
precisão numérica IEEE-754, vetorização SIMD, busca HNSW, threshold adaptativo
e auto-calibração do `semantic-cache-rs`.

## 1. Similaridade Cosseno e Distância Angular

Para dois vetores não nulos $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$
($d \in \{384, 768, 1536, 3072\}$):

$$\text{cos}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2}, \qquad \|\mathbf{a}\|_2 = \sqrt{\sum_{i=0}^{d-1} a_i^2}$$

A distância cosseno usada pelo índice e pelo avaliador `eval-accuracy` é
$d_{\cos}(\mathbf{a}, \mathbf{b}) = 1 - \text{cos}(\mathbf{a}, \mathbf{b}) \in [0, 2]$,
relacionada ao ângulo $\theta \in [0, \pi]$ por $\text{cos}(\mathbf{a}, \mathbf{b}) = \cos\theta$
e à distância euclidiana quadrática na esfera unitária por
$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|_2^2 = 2\,(1 - \hat{\mathbf{a}} \cdot \hat{\mathbf{b}})$.

**Exemplo verificado**: para $\mathbf{a} = (3, 4)$ ($\|\mathbf{a}\|_2 = 5$) e
$\mathbf{b} = (6, 8)$ ($\|\mathbf{b}\|_2 = 10$), temos
$\mathbf{a} \cdot \mathbf{b} = 50$ e $\text{cos}(\mathbf{a}, \mathbf{b}) = 1.0$.
Para $\mathbf{a} = (1, 0)$ e $\mathbf{b} = (0, 1)$, temos $\text{cos} = 0.0$ e
$d_{\cos} = 1.0$. Vetor vazio ou $\|\mathbf{a}\|_2 = 0$ retorna erro (`ZeroNorm`).

## 2. Normalização L2 e Equivalência na Esfera Unitária

Na ingestão (`prep_vec`), cada vetor é projetado na esfera unitária
$\mathbb{S}^{d-1}$:

$$\hat{\mathbf{a}} = \frac{\mathbf{a}}{\|\mathbf{a}\|_2} \implies \|\hat{\mathbf{a}}\|_2 = 1 \implies \text{cos}(\mathbf{a}, \mathbf{b}) = \hat{\mathbf{a}} \cdot \hat{\mathbf{b}}$$

A equivalência reduz a busca no HNSW a um único produto escalar entre vetores
pré-normalizados.

## 3. Estabilidade Numérica IEEE-754 `f32` e FMA

Em ponto flutuante `f32` ($\epsilon_{\text{mach}} = 2^{-23} \approx 1.19 \times 10^{-7}$):

- **Norma em `f64`**: `prep_vec` e `local_embed::mean_pool_and_normalize`
  acumulam $\sum a_i^2$ em `f64` antes da raiz quadrada, evitando *overflow* ou
  perda de precisão para $d = 3072$.
- **Ordem de redução SIMD e FMA**: os kernels `Avx2Fma` (8 vias,
  `_mm256_fmadd_ps`) e `Neon` (4 vias, `vfmaq_f32`) somam em $W$ acumuladores
  paralelos (redução em árvore) com fusão multiplicação-soma (sem arredondamento
  intermediário), limitando o erro relativo frente ao kernel `Scalar` a
  $\le 10^{-4}$ para vetores normalizados em $d \le 3072$.

## 4. Vetorização SIMD e Tratamento de Cauda

Seja $W$ a largura da via ($W=8$ para `Avx2Fma`/`Avx512`, $W=4$ para `Neon`,
$W=1$ para `Scalar`):

$$d = q \cdot W + r, \qquad q = \lfloor d / W \rfloor, \qquad r = d \bmod W$$

O laço principal executa $q$ iterações vetorizadas sobre `chunks_exact(W)` e
os $r$ elementos finais são acumulados no epílogo escalar (zero para
$d \in \{384, 768, 1536, 3072\}$). `AlignedVector` alinha a 32 bytes com
*padding* de zeros até múltiplo de 8.

## 5. Complexidade da Busca HNSW

O índice HNSW constrói um grafo hierárquico de camadas esparsas com grau máximo
$M$ e fator de busca $efSearch$:

- **Busca aproximada**: complexidade esperada $\mathcal{O}(\log N \cdot M \cdot d)$
  para $N$ entradas indexadas, com cálculo de distância acelerado pelo kernel
  SIMD ativo.
- **Inserção**: $\mathcal{O}(\log N \cdot M \cdot efConstruction \cdot d)$.

## 6. Threshold Adaptativo e Auto-Calibração

- **Threshold adaptativo** (`adaptive_threshold.rs`): ajusta o limiar mínimo
  entre $[\tau_{\min}, \tau_{\max}]$ segundo a contagem de tokens $T$ do prompt
  (entre `short_tokens` e `long_tokens`), usando interpolação linear, raiz
  quadrada ou logarítmica, mantendo monotonicidade.
- **Auto-calibração por feedback** (`auto_calibrate.rs`): sobre janela
  deslizante de tamanho máximo $W_f$ (com guarda $n \ge n_{\min}$), calcula a
  taxa de feedback negativo $\hat{p}_{\text{neg}} = k_{\text{neg}} / n$ e
  aplica passo limitado $\Delta\tau$ fora da banda de histerese
  $[p^* - h, \, p^* + h]$, clampado em $[\tau_{\min}, \tau_{\max}]$:

$$\tau_{t+1} = \text{clamp}\!\left(\tau_t + \Delta\tau \cdot \text{sign}_{\text{hyst}}(\hat{p}_{\text{neg}} - p^*), \; \tau_{\min}, \; \tau_{\max}\right)$$
