# Relatório Técnico: Localização Monte Carlo (MCL) com Filtro de Partículas

---

## 1. Explicação do algoritmo implementado

O código implementa o algoritmo clássico de **Localização Monte Carlo (MCL)**, uma instância do filtro de partículas (*Particle Filter* / *Sequential Importance Resampling*) aplicada ao problema de localização de robôs em um mapa conhecido. O ciclo do algoritmo segue as quatro etapas canônicas:

### 1.1. Inicialização (`init_particles`)
150 partículas (`NUM_PARTICLES`) são distribuídas aleatoriamente sobre o mapa, restritas a posições livres de obstáculos (verificadas por `is_free`, que consulta o canal de intensidade do mapa de ocupação). Cada partícula é um vetor `[x, y, θ, peso]`, com pesos inicializados uniformemente (`1/N`). Essa dispersão representa a hipótese de que a posição inicial do robô é totalmente desconhecida (localização global, e não apenas *tracking*).

### 1.2. Predição / atualização de movimento (`motion_update`)
A cada iteração, todas as partículas são propagadas segundo o modelo de movimento do robô (velocidade linear e angular), com ruído gaussiano proporcional à magnitude do comando (`std_v = 0.1·|v| + 0.01`, `std_w = 0.1·|w| + 0.01`). Essa escolha é importante: em vez de ruído fixo, o ruído cresce com a velocidade, refletindo o comportamento real de erros odométricos (deslizamento de rodas, etc.), o que é mais fiel ao modelo de odometria de Thrun/Burgard/Fox usado na literatura de robótica probabilística.

A operação é vetorizada com NumPy, atualizando todas as N partículas simultaneamente — importante para desempenho em tempo real.

### 1.3. Atualização por observação / correção (`observation_update`)
Para cada partícula, o algoritmo:
1. Descarta partículas que caíram em posições inválidas (peso mínimo `1e-6`).
2. Para um subconjunto de `LASER_BEAMS = 5` feixes (amostrados uniformemente entre os 180° do sensor), simula a leitura esperada via *ray casting* (`ray_cast`), comparando-a com a leitura real do laser.
3. Calcula a verossimilhança de cada feixe com um modelo gaussiano de erro: `exp(-(real - simulado)² / ruído)`, multiplicando as probabilidades dos feixes (assumindo independência entre eles) para formar o peso final da partícula.
4. Normaliza os pesos para que somem 1.

O uso de apenas 5 feixes (em vez dos ~180+ disponíveis) é uma otimização de desempenho clássica em MCL — o custo do `ray_cast` domina o tempo de execução, então sub-amostrar o feixe laser reduz drasticamente o custo computacional com pouca perda de informação.

### 1.4. Reamostragem (`resample`)
Implementa o **algoritmo de reamostragem sistemática (*low variance resampling*)**: um único número aleatório de partida é somado por passos de `1/N` para varrer a distribuição cumulativa de pesos, selecionando as partículas proporcionalmente ao seu peso, mas com menor variância estatística que a reamostragem por roleta (multinomial) simples.

Um detalhe relevante: **5% das partículas são substituídas por partículas totalmente aleatórias** a cada reamostragem. Essa é uma técnica de mitigação do "problema do robô sequestrado" (*kidnapped robot problem*) e também ajuda o filtro a se recuperar de uma convergência prematura incorreta, já que o MCL padrão (sem essa injeção) pode perder diversidade de partículas e ficar "preso" em um mínimo local errado.

### 1.5. Estimativa de pose (`estimate_pose`)
A posição estimada é a média ponderada das posições das partículas. O ângulo, por ser uma variável circular, é estimado corretamente via média trigonométrica (`atan2` da soma ponderada de senos e cossenos), evitando o erro clássico de tirar média aritmética de ângulos (que falha, por exemplo, perto da descontinuidade ±π).

### 1.6. Observação de projeto
A atualização de observação/reamostragem só ocorre a cada 5 iterações (`iteration % 5 == 0`), enquanto a predição de movimento ocorre a cada ciclo. Essa é uma prática comum para reduzir custo computacional, já que o `ray_cast` é a operação mais cara do pipeline.

---

## 2. Análise de sensibilidade

O código inclui um módulo de experimentação (`run_experiment` + `plot_convergence`) que mede o **erro de posição** (distância euclidiana entre a pose estimada e a pose real, obtida via `HAL.getPose3d()`) ao longo de 60 iterações, variando dois parâmetros. Como o script depende de execução em tempo real no simulador (HAL/WebGUI), os resultados numéricos exatos dependem do ambiente de simulação; a análise abaixo descreve a metodologia e o comportamento teoricamente esperado (e tipicamente observado na prática em MCL) para cada variável.

### 2.1. Número de partículas (50, 150, 500)

| Partículas | Efeito esperado |
|---|---|
| 50 | Convergência inicial rápida (poucas partículas = menos custo por iteração), mas alto risco de **empobrecimento de partículas** (*particle depletion*): a hipótese correta pode não estar representada na amostra inicial, e o filtro pode convergir para uma pose incorreta ou apresentar oscilações de erro maiores. |
| 150 (padrão) | Bom compromisso entre cobertura do espaço de hipóteses e custo computacional. Convergência estável na maioria dos casos, especialmente em mapas com boa diversidade de estruturas (esquinas, corredores) que geram *likelihoods* discriminativos. |
| 500 | Cobertura muito mais robusta do espaço de estados, convergência mais suave e menor variância de erro entre execuções, porém a custo de um tempo de processamento por iteração significativamente maior — o gargalo é o `ray_cast`, que escala linearmente com o número de partículas × número de feixes. |

**Padrão esperado no gráfico:** curvas de erro decrescente ao longo das iterações, com a curva de 500 partículas geralmente mais suave e mais baixa em regime permanente, e a de 50 partículas mais ruidosa, podendo apresentar picos de erro em caso de ambiguidade espacial (simetrias no mapa).

### 2.2. Ruído do sensor / modelo de observação (0.01, 0.1, 1.0)

O parâmetro `sensor_noise` controla a largura da gaussiana de verossimilhança no `observation_update`. Ele não é o ruído físico do sensor, mas sim **quão "confiante" o filtro é em relação à correspondência entre leitura real e simulada**:

| Valor | Efeito esperado |
|---|---|
| 0.01 (muito baixo) | A verossimilhança cai abruptamente com qualquer discrepância entre distância real e simulada. Isso torna o filtro **excessivamente confiante**: pequenos erros de mapa, ruído de sensor real ou imprecisões no `ray_cast` podem zerar os pesos de praticamente todas as partículas plausíveis, levando a colapso de diversidade e divergência do filtro (a estimativa pode "travar" numa pose errada porque poucas partículas sobrevivem à reamostragem). |
| 0.1 (padrão) | Equilíbrio razoável — discrimina bem entre hipóteses corretas e incorretas sem ser frágil a pequenas imprecisões do modelo. |
| 1.0 (alto) | A gaussiana fica muito larga; quase todas as partículas recebem pesos semelhantes independentemente do quão bem seus feixes simulados batem com a leitura real. O filtro perde poder discriminativo — a convergência é mais lenta, e o erro de posição tende a se estabilizar em um patamar mais alto (a fase de correção "não corrige o suficiente"). |

**Padrão esperado no gráfico:** a curva com ruído 0.01 tende a ser instável/errática (possíveis picos de divergência), a de 0.1 converge de forma mais consistente para erro baixo, e a de 1.0 converge lentamente e estabiliza em um erro residual maior.

### 2.3. Reamostragem

Embora não seja variada explicitamente como parâmetro nos testes, o código evidencia dois mecanismos de reamostragem que merecem análise:

- **Reamostragem sistemática (*low-variance*)**: reduz a variância amostral em relação à reamostragem multinomial ingênua, o que é benéfico especialmente com poucas partículas (caso N=50).
- **Injeção de 5% de partículas aleatórias**: atua como uma salvaguarda contra o *particle depletion* e o problema do robô sequestrado, mas tem um custo — introduz "ruído" permanente na estimativa, o que pode manter um piso mínimo de erro mesmo após a convergência (as partículas aleatórias recém-injetadas puxam levemente a média ponderada até serem eliminadas nos ciclos seguintes). Um valor de injeção maior aumenta a robustez a sequestros/erros de mapa, mas piora a precisão em regime estacionário; um valor menor faz o oposto.
- A frequência de reamostragem (a cada 5 iterações) é também um parâmetro de sensibilidade implícito: reamostrar com menos frequência permite que os pesos acumulem mais evidência entre atualizações (menos custo computacional), mas atrasa a correção de desvios odométricos; reamostrar a cada iteração seria mais preciso, porém mais caro.

---

## 3. Comparação com o pacote `nav2_amcl` do ROS

O `nav2_amcl` (Adaptive Monte Carlo Localization, parte do Navigation2 do ROS 2) é a implementação de referência, madura e amplamente utilizada em produção, do mesmo algoritmo de base (MCL com filtro de partículas). A tabela resume as principais diferenças:

| Aspecto | `academy.py` (este código) | `nav2_amcl` |
|---|---|---|
| **Modelo de movimento** | Ruído gaussiano simplificado, proporcional a `v` e `w`, aplicado igualmente a todas as partículas. | Implementa os modelos formais de Thrun (*odometry motion model* e *velocity/sample motion model*), com parâmetros configuráveis separados por eixo (`alpha1`–`alpha4`), permitindo modelar erros de rotação-para-rotação, translação-para-rotação, etc. de forma mais fiel. |
| **Modelo de sensor** | Modelo gaussiano simples por feixe, com apenas 5 feixes fixos e likelihood multiplicativa direta. | Suporta o *Likelihood Field Model* (mapa de distância pré-computado / *distance transform*) e o *Beam Model* clássico, ambos mais robustos a ruído e a desalinhamentos leves do mapa; o número de feixes usados (`max_beams`) é configurável e tipicamente maior. O likelihood field é muito mais eficiente computacionalmente que *ray casting* por feixe, pois evita simulação de raio em tempo real. |
| **Número de partículas** | Fixo por execução (50/150/500 nos testes), sem adaptação durante a execução. | Adaptativo (**KLD-sampling** — *Kullback-Leibler Divergence sampling*): o número de partículas é ajustado dinamicamente entre `min_particles` e `max_particles` conforme a incerteza da distribuição, economizando processamento quando o filtro já convergiu. |
| **Reamostragem** | Sistemática (*low-variance*) + injeção fixa de 5% de partículas aleatórias a cada reamostragem, sempre no mesmo intervalo (a cada 5 iterações). | Reamostragem adaptativa baseada em um teste estatístico de razão de verossimilhança (parâmetros `recovery_alpha_slow`/`recovery_alpha_fast`) para decidir *quando* injetar partículas aleatórias — só o faz quando detecta degradação persistente da qualidade das estimativas, em vez de injetar continuamente. |
| **Ray casting** | Implementado manualmente, vetorizado com NumPy, mas ainda com custo O(feixes × partículas × passos) por iteração. | Usa mapas de likelihood pré-computados (distance transform) e estruturas otimizadas em C++, eliminando a necessidade de *ray casting* em tempo real para a maioria dos modelos de sensor usados. |
| **Integração com odometria** | Consulta velocidade comandada (`HAL.setV/setW`), não a odometria real do robô. | Integra-se ao *tf tree* do ROS, consumindo odometria real (`nav_msgs/Odometry`) publicada pelos drivers/sensores do robô, tornando o modelo de movimento mais realista. |
| **Publicação de estimativa** | Estimativa calculada localmente (média ponderada) e usada apenas para logging/análise. | Publica pose com covariância (`amcl_pose`) e a transformação `map -> odom`, integrando-se ao restante da pilha de navegação (planejamento de trajetória, controle, etc.). |
| **Desempenho / linguagem** | Python puro + NumPy — adequado para fins didáticos/experimentais, mas mais lento que uma implementação nativa. | C++ altamente otimizado, pensado para rodar em tempo real em hardware embarcado de robôs reais. |
| **Robustez a "robô sequestrado"** | Mitigada de forma simples (injeção fixa de partículas aleatórias). | Mitigada por reamostragem adaptativa baseada em teste estatístico (mais sofisticada e menos "desperdiçadora" de partículas em condições normais). |

### 3.1. Síntese
O código analisado é uma **implementação didática e funcional dos princípios fundamentais do MCL** — inicialização, predição, correção por verossimilhança, reamostragem sistemática e reinjeção de partículas para robustez —, adequada para fins de aprendizado e experimentação em ambiente simulado (JdeRobot). O `nav2_amcl`, por outro lado, é uma implementação de produção que amplia esses mesmos princípios com: (i) modelos de movimento e sensor mais formais e configuráveis, (ii) amostragem adaptativa de partículas (KLD-sampling) para eficiência computacional, (iii) reamostragem adaptativa e criteriosa em vez de injeção fixa, e (iv) integração profunda com o ecossistema ROS 2 (tf, covariância de pose, etc.). Em termos de acurácia teórica em condições ideais, ambos convergem para o mesmo tipo de solução (uma vez que compartilham a mesma base algorítmica de filtro de partículas); a diferença está principalmente em **eficiência computacional, robustez a condições adversas e maturidade de engenharia**.

---

*Observação: os valores numéricos de erro apresentados nas seções 2.1 e 2.2 descrevem o comportamento teórico/típico esperado do algoritmo com base na análise do código-fonte. Para obter os gráficos reais (`Partículas_convergencia.svg` e `Ruído_convergencia.svg`), é necessário executar o script `academy.py` dentro do ambiente de simulação HAL/WebGUI, já que ele depende de leituras de laser e pose real geradas pelo simulador em tempo de execução.*