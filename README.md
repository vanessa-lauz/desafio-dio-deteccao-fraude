# desafio-dio-deteccao-fraude
# Detecção de Fraude em Cartão de Crédito

Projeto de *Machine Learning* ponta a ponta para detecção de fraudes em transações financeiras altamente desbalanceadas, desenvolvido no Google Colab. O foco está em escolher métricas adequadas para cenários de classe rara, evitar vazamento de dados (*data leakage*) e justificar decisões de negócio com base no *trade-off* entre recall e precisão.

---

## 1. O Problema e o Desbalanceamento

A base utilizada possui **284.807 transações** e **31 colunas**, com apenas **~0,17%** de fraudes (~0,001729 no treino e ~0,001720 no teste). No conjunto de teste há **56.962 transações**, sendo **98 fraudes reais** e **56.864 transações legítimas**.

Nesse cenário, a **acurácia engana**: um modelo ingênuo que sempre prevê "não fraude" já ultrapassa 99,8% de acurácia sem capturar nenhuma fraude. Por isso, a avaliação foi guiada pelas métricas da **classe 1 (fraude)**:
* **Recall:** proporção de fraudes reais capturadas (prioridade para reduzir prejuízo direto).
* **Precisão:** proporção de alertas que realmente eram fraude (importante para evitar bloqueios indevidos e custo operacional).
* **F1-Score:** equilíbrio harmônico entre precisão e recall.
* **PR-AUC (Precisão-Recall):** mais informativa que a curva ROC em bases extremamente desbalanceadas.

---

## 2. Preparação dos Dados

* **Carregamento via link:** o dataset não foi incluído neste repositório por exceder o limite de 100 MB do GitHub; o notebook realiza a leitura diretamente da fonte original.
* **Transformação de valor:** criação da variável `Amount_log` utilizando `np.log1p(df["Amount"])` para reduzir a assimetria de valores extremos.
* **Divisão estratificada:** separação em treino e teste com `stratify=y`, preservando a mesma proporção de fraudes (~0,17%) em ambos os conjuntos.
* **Prevenção de vazamento:** o `StandardScaler` foi encapsulado dentro de `Pipeline` junto aos modelos, garantindo que a padronização fosse ajustada apenas sobre os dados de treino (e por *fold* na validação cruzada).

---

## 3. Comparação de Modelos

Foram avaliados três modelos: **Regressão Logística** (*baseline*), **Random Forest** com `class_weight="balanced"` e **XGBoost** com `scale_pos_weight` e ajuste via `GridSearchCV`.

| Modelo | ROC-AUC | PR-AUC | Recall (Classe 1) | Precisão (Classe 1) | F1-Score (Classe 1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LogReg_baseline (limiar 0.5)** | 0,960 | 0,737 | 0,6531 | 0,8312 | 0,7314 |
| **RandomForest_balanced (limiar 0.5)** | 0,953 | **0,871** | 0,7653 | **0,9615** | **0,8523** |
| **XGBoost tunado (limiar 0.5)** | **0,986** | 0,853 | **0,8980** | 0,1317 | 0,2298 |
| **XGBoost tunado (limiar 0.3)** | **0,986** | 0,853 | **0,9184** | 0,0578 | 0,1088 |

**Destaques:**
* O **Random Forest balanceado** entregou o melhor conjunto de métricas da classe 1 no limiar padrão (**F1 = 0,8523**, **precisão = 0,9615**, **recall = 0,7653**) e o maior **PR-AUC (`0,871`)**.
* A **Regressão Logística** ficou como *baseline* competitivo (`F1 = 0,7314`, precisão `0,8312`).
* O **XGBoost** com `scale_pos_weight` alcançou o maior **ROC-AUC (`0,986`)** e o maior **recall**, priorizando a captura de fraudes ao custo de um volume alto de falsos positivos.

**Modelo escolhido:** Random Forest balanceado. Em relação ao XGBoost no limiar 0,5, ele captura 13 fraudes a menos (75 contra 88), mas reduz os falsos positivos de 580 para 3. Se a prioridade absoluta fosse o recall, o XGBoost seria a escolha.


## 4. Limiar de Decisão (`0.5` vs `0.3`) e Interpretabilidade (SHAP)

### Análise do limiar no XGBoost (GridSearchCV)
Os melhores parâmetros encontrados no `GridSearchCV` incluíram `learning_rate=0.05` e `max_depth=3`. A comparação entre os limiares no conjunto de teste (98 fraudes reais) mostrou:

* **Limiar 0.5** — Matriz de confusão: `[[56284, 580], [10, 88]]`
  * Captura **88 de 98** fraudes (**recall 0,8980**), deixando passar 10.
  * Gera **580 falsos positivos** (**precisão 0,1317**, **F1 0,2298**).
* **Limiar 0.3** — Matriz de confusão: `[[55397, 1467], [8, 90]]`
  * Captura **90 de 98** fraudes (**recall 0,9184**), deixando passar 8.
  * Gera **1.467 falsos positivos** (**precisão 0,0578**, **F1 0,1088**).

**Decisão:** reduzir o limiar de `0,5` para `0,3` recuperou apenas **+2 fraudes**, mas adicionou **+887 falsos positivos**. Em um cenário operacional real, esse aumento de atrito e revisão manual torna o limiar `0,3` desproporcionalmente caro para o ganho obtido — justificando manter o corte em **`0,5`** (ou calibrar um limiar intermediário conforme o custo de negócio).

### O que o SHAP mostrou
As variáveis com maior impacto nas previsões foram **V14**, **V4** e **V10**. Como são componentes de PCA, não é possível saber o que representam na transação original.

---

## 5. O que mudei em relação ao caminho da Expert

* **Uso explícito de `scale_pos_weight` no XGBoost** para lidar com o desbalanceamento extremo durante o treino.
* **Avaliação crítica do limiar `0,3`:** em vez de apenas adotá-lo para aumentar recall, documentei o impacto real na matriz de confusão (+2 fraudes vs. +887 alertas falsos).
* **Execução enxuta do SHAP:** utilização de amostra do conjunto de teste padronizado para viabilizar a renderização rápida no Google Colab sem estouro de memória.

---

## Estrutura do Repositório

* `Desafio.ipynb` — notebook completo com todas as saídas, tabelas e gráficos salvos.
* `README.md` — documentação do problema, decisões de modelagem e análise dos resultados.

---

## Como Reproduzir

1. Abra o arquivo `Desafio.ipynb` no Google Colab.
2. Execute **Ambiente de execução → Reiniciar sessão e executar tudo**.
3. O dataset será carregado diretamente pelo link configurado na primeira célula.
