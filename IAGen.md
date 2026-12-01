# Uso de IA Generativa

## Declaração

Usamos a LLM Claude como assistente de programação. Ele foi usado para escrever e revisar código, rodar avaliações e resumir resultados, analisar erros e revisar a documentação. Os rótulos manuais, decisões de projeto e os números do relatório também são nossos, sendo cada um conferido nas avaliações do repositório. Notamos que grande parte dos históricos de sessão foram relacionados a discussões sobre possíveis escolhas de projeto. Julgamos esses não relevantes para este documento, que tange à geração de código com IA, e os omitimos desse relatório.

## Como trabalhamos

Cada mudança no pipeline foi medida no dev antes de ser aceita, e funcionalidades que porventura pioravam a nota foram revertidas, e o conjunto de validação só foi usado para a medida final. Utilizamos a IA para revisar e apontavar rótulos suspeitos, mas quem conferia a foto e corrigia éramos nós. Ainda, as rodadas pesadas rodaram no servidor da UFSC: a IA preparava os comandos, principalmente no que tangia a configurações de ambiente e utilização de paralelismo, e nós rodávamos e trazíamos os resultados. Por fim, o código entrou na `main` por pull requests revisados por outro integrante.

## Prompts

**Dados e ambiente**

- "Como baixar o `food.parquet` do dataset do Open Food Facts no Hugging Face? Existe alguma forma mais eficiente que download diretamente via browser?"
- "Existe uma forma de fixar a revisão do `food.parquet`? Ele é atualizado diariamente, e os resultados estão instáveis por conta disso."
- "Configure o ambiente com pixi, incluindo o Tesseract em português. Seguindo testes realizados, as notas de OCR mudam com a versão das bibliotecas."

**Regras da ANVISA**

- "Implemente os limites do Anexo XV da IN 75/2020 como lógica pura. Com a base desconhecida, só decida quando os limites de sólido e líquido concordam. Um valor ausente deve dar inconclusivo."

**Verso clássico**

- "Meça uma linha de base aplicando Tesseract na foto inteira em 150 produtos do dev."
- "Localize a tabela pelas linhas com abertura morfológica proporcional à altura do texto, corrija a inclinação e meça cada etapa."
- "Agora, teste a correção da curvatura ajustando um polinômio às linhas horizontais da tabela."
- "Acrescente o RapidOCR e escolha a regra de combinação com o Tesseract em 300 produtos. Depois confira a regra nos outros."
- "Crie uma ferramenta web para rotularmos à mão os valores, a base e o tipo da foto."
- "Classifique o tipo da foto por evidências de cada formato e não leia as que não podem ser verificadas."

**Frente e aplicativo**

- "Treine um detector YOLO26n do selo com as nossas caixas, com validação cruzada em 5 partes por código de barras, e exporte para ONNX."
- "Faça também um localizador do selo sem modelo treinado, usando o desenho fixo do painel."
- "Crie o app em FastAPI com o veredito, e uma avaliação de ponta a ponta contra os rótulos manuais."

**Análise de erros**

- "Explique cada falsa acusação do dev, para que eu investigue mais a fundo as falhas da pipeline."
- "Meça de onde vem cada valor lido e quanto cada fonte acerta."

**Pipeline aprendido**

- "Quero criar um segundo pipeline neste projeto, que use um modelo de IA, como o YOLO, para ter resultados melhores que o pipeline atual. Ele pode ser treinado com o dev rotulado à mão. Discuta se a YOLO de fato é a melhor opção, ou se deveríamos testar com outra IA"
- "Para que não tenhamos que gerar todas as caixas de teste manualmente, creio que seja possível gerar parte delas automaticamente, casando os valores dos rótulos com as palavras lidas pelo OCR. Rascunhe uma implementação disso, e mande os casos ambíguos para revisão."
- "Revise os resultados que conseguimos para a segunda pipeline, e crie um relatório contendo cada valor que o aprendido perde, em que etapa ele se perdeu e se o clássico acertou."
- "Teste detectores maiores, me retorne a tabela de confusão binária deles, junto de métricas estatísticas sobre ela. Também, retorne métricas sobre o tempo utilizado na execução desses detectores."

**Relatório e apresentação**

- "Revise o relatório e apresentação. Há algum erro específico que passou despercebido?"

## O código gerado

- **Dados** (`src/ingestion`, `src/preprocessing`): baixam o snapshot fixado, filtram os produtos do Brasil e os pares de fotos dentro do intervalo de datas, e separam dev e val pelo MD5 do código de barras. Usamos MD5 porque o `hash()` do Python muda a cada execução.
- **Regras** (`src/rules/anvisa.py`): `is_required` compara o valor com o limite da base. Com a base desconhecida, o valor acima do limite de sólido exige o selo e o abaixo do limite de líquido não exige; entre os dois, a resposta é `None`. A mesma função avalia os valores do OFF, dos rótulos e das fotos.
- **Verso clássico** (`src/vision/back`):
  - `locate.py` acha as linhas da tabela por abertura morfológica (elementos de 8× e 4× a altura do texto), pega o maior grupo conexo, corrige a inclinação com Hough e endireita a curvatura ajustando cúbicas às linhas horizontais, usando `cv2.remap`.
  - `ocr.py` prepara a imagem para o Tesseract: texto com cerca de 30 px, binarização de Sauvola e linhas apagadas. O RapidOCR recebe o recorte colorido. Cada valor vem do RapidOCR e, quando ele não lê nada, do Tesseract.
  - `parse.py` agrupa as palavras em linhas e pega o número alinhado com a coluna "100 g", ou o primeiro número à direita do rótulo. As outras regras vieram de erros vistos: milhar, valores colados, vírgula perdida e a frase "não contém quantidades significativas".
  - `orient.py` propõe giros pelo OSD do Tesseract. Um giro só é mantido se a leitura melhorar.
- **Frente** (`src/vision/front`): `warnings.py` usa uma linha "ALTO EM" como âncora e junta as linhas próximas de altura parecida. `locate.py` procura retângulos com a moldura e as letras do painel em vários limiares. Nos dois casos, o OCR do recorte decide quais selos aparecem.
- **Detector ONNX** (`src/vision/common/detector.py`): faz o mesmo letterbox do treino, roda o modelo no ONNX Runtime, aplica NMS por classe quando o modelo não vem com NMS e converte as caixas de volta para a foto.
- **Verso aprendido** (`src/vision/back_ml`):
  - Um classificador YOLO-cls decide se a foto é legível. A foto só é recusada como formato antigo com probabilidade maior ou igual a 0,9.
  - Um detector YOLO acha a tabela, o cabeçalho, as células dos três nutrientes e a frase. Ele roda de novo no recorte da tabela e, para valores que faltam, em ladrilhos e com limiar baixo.
  - O RapidOCR roda só o reconhecimento em cada célula. É por isso que o aprendido é mais rápido.
  - `hybrid.py` combina os dois versos: valores que concordam são mantidos, e valores que discordam viram inconclusivo.
- **Treino** (`src/training`):
  - `autobox.py` cria as caixas de treino: a caixa de cada célula é a palavra do OCR com o valor do rótulo, na linha do nutriente e fora das colunas de porção e %VD.
  - Os scripts de treino usam 5 partes por código de barras, épocas fixas e um modelo final com todo o dev.
  - `processes.py` evitou o estouro de memória: os workers usam `spawn` e cada parte treina em um processo próprio.
- **Avaliação e app** (`src/evaluation`, `web/`): as fotos recusadas contam como erro. O veredito do app é não conforme quando há uma divergência definida, inconclusivo quando falta informação e conforme nos outros casos.
