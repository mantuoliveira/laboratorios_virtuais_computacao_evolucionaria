# Laboratorios de Computacao Evolucionaria

Este repositorio reune aplicativos interativos em Python para apoiar aulas e experimentos de Computacao Evolucionaria e Otimizacao. Cada laboratorio abre uma interface grafica com controles de parametros, visualizacao em tempo real e indicadores de convergencia.

Os scripts foram pensados para uso didatico: voce pode ajustar parametros, iniciar a simulacao, pausar, resetar e observar como cada algoritmo evolui no espaco de busca.

## Laboratorios incluidos

- `gradient_descent_lab.py`: laboratorio de gradiente descendente em 2D com funcoes classicas, taxa de aprendizagem, opcao de correcao Hessiana (Newton) e modo ADAM.
- `binary_genetic_algorithm_lab.py`: laboratorio de algoritmo genetico binario com selecao por torneio, elitismo, mutacao e monitoramento da populacao sobre a funcao objetivo.
- `differential_evolution_lab.py`: laboratorio de evolucao diferencial com multiplas estrategias DE, parametros `F` e `CR`, historico da populacao e visualizacao direcional dos vetores de diferenca.
- `ant_colony_tsp_lab.py`: laboratorio de colonia de formigas para o problema do caixeiro-viajante, com instancias de cidades, variantes `AS`, `AS Elitista` e `ACS`, alem da matriz de feromonio.

## Requisitos

- Python 3.10 ou superior
- `tkinter`
- `numpy`
- `matplotlib`

Se estiver usando Linux, talvez seja necessario instalar o suporte do Tk separadamente pelo gerenciador de pacotes do sistema.

## Como executar

No diretorio do repositorio:

```bash
python3 gradient_descent_lab.py
python3 binary_genetic_algorithm_lab.py
python3 differential_evolution_lab.py
python3 ant_colony_tsp_lab.py
```

Se quiser isolar o ambiente:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

Observacao: `tkinter` normalmente ja acompanha a instalacao padrao do Python em Windows e macOS.

## O que cada laboratorio mostra

### Gradiente descendente

- Superficie ou contornos de funcoes objetivo em 2D
- Trajetoria iterativa do ponto inicial ate uma solucao
- Evolucao do custo ao longo das iteracoes
- Comparacao entre descida simples, Newton e ADAM
- Salvaguardas contra divergencia numerica

### Algoritmo genetico binario

- Codificacao binaria de variaveis reais
- Distribuicao da populacao no espaco de busca
- Evolucao do melhor valor e da media da populacao
- Efeitos de tamanho da populacao, numero de bits, torneio, crossover e mutacao

### Evolucao diferencial

- Populacao real em funcoes objetivo bidimensionais
- Comparacao entre estrategias como `DE/rand/1/bin` e `DE/best/1/bin`
- Impacto dos parametros `F`, `CR` e `NP`
- Historico de desempenho e grafico polar dos vetores de diferenca

### Colonia de formigas para TSP

- Mapa de cidades e melhor rota encontrada
- Evolucao do comprimento medio e do melhor percurso
- Visualizacao da matriz de feromonio
- Comparacao entre diferentes variantes de ACO
- Controle de parametros como `alpha`, `beta`, `rho`, `Q`, `q0` e `xi`

## Sugestoes de uso em aula

- Comparar como diferentes algoritmos reagem a funcoes com multiplos minimos locais.
- Alterar um parametro por vez e observar seu efeito na convergencia.
- Discutir equilibrio entre exploracao e explotacao.
- Usar as interfaces como apoio visual durante explicacoes teoricas.

## Estrutura do repositorio

```text
.
|-- README.md
|-- gradient_descent_lab.py
|-- binary_genetic_algorithm_lab.py
|-- differential_evolution_lab.py
`-- ant_colony_tsp_lab.py
```

## Observacoes

- Os laboratorios sao aplicativos independentes; nao ha um pacote unico para instalacao.
- O foco do repositorio e visualizacao e experimentacao interativa, nao benchmark de desempenho.
- Os nomes de botoes, parametros e mensagens da interface estao em portugues.
