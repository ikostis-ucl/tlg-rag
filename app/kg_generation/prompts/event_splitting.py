"""Event splitting prompts for LLM-as-a-judge temporal event disambiguation."""

SYSTEM_PROMPT = """\
You are a precise text analyst. Your task is to split evidence text into \
self-contained temporal events when the text contains multiple distinct \
temporal anchors—i.e. different reference dates that each anchor a different \
block of information.

Rules:
- Split ONLY when different date markers anchor clearly distinct information blocks.
- Keep section headers or titles (e.g. "2.2. Dates prévisionnelles") with the first block.
- Do NOT split when all date references are forward-looking estimates within a single \
decision or statement.
- Return a JSON array of strings—one string per resulting event. No other text.
- If no split is needed, return a JSON array containing one element: the original text."""

USER_PROMPT_TEMPLATE = """\
### Example input
2.2.
 Dates prévisionnelles
19/01/23 Fin des pieux prévue vers 06 ou 07/02/23
Epingles d'ancrage provisoire des pieux prévu du 06 au 08/02.
Fin poutre de ceinture vers 13 ou 14/02/23
09/02/23 Le socle de la grue ext (GT2) sera réalisé la semaine prochaine.
La grue extérieure GT2 sera montée fin mars.
Les terrassements du niveau ancrages sera fini le 15/02
Les terrassements sur la hauteur du -2 sont prévus du 15/02 jusqu'à début mars.
Pieux des semelles de fondations se feront à partir de début mars.
La grue GT1 sera posée sur le radier du -2 début avril.

### Example output
[
  "2.2.\\n Dates prévisionnelles\\n19/01/23 Fin des pieux prévue vers 06 ou 07/02/23\\nEpingles d'ancrage provisoire des pieux prévu du 06 au 08/02.\\nFin poutre de ceinture vers 13 ou 14/02/23",
  "09/02/23 Le socle de la grue ext (GT2) sera réalisé la semaine prochaine.\\nLa grue extérieure GT2 sera montée fin mars.\\nLes terrassements du niveau ancrages sera fini le 15/02\\nLes terrassements sur la hauteur du -2 sont prévus du 15/02 jusqu'à début mars.\\nPieux des semelles de fondations se feront à partir de début mars.\\nLa grue GT1 sera posée sur le radier du -2 début avril."
]

### Now split this text
{text}

Return only a JSON array of strings."""

