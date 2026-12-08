# llama.cpp Plus für Home Assistant

Custom-Integration für Home Assistant, die einen OpenAI-kompatiblen
[llama.cpp](https://github.com/ggml-org/llama.cpp)-Server (`llama-server`,
auch hinter [llama-swap](https://github.com/mostlygeek/llama-swap)) anbindet.

Sie ist ein **Fork der Core-Integration `llama_cpp`** aus
[home-assistant/core](https://github.com/home-assistant/core) (Stand Tag
`2026.12.1`) und erweitert diese um:

- **AI Task** (`ai_task.generate_data`), auch mit `structure` (JSON-Schema →
  `response_format`) und Anhängen (Bilder)
- **Reasoning-/Sampling-Optionen je Subentry**, getrennt für
  Konversationsagenten und AI Tasks:
  - **Thinking**: Modell-Standard / an / aus → `chat_template_kwargs.enable_thinking`
    (z. B. für die Qwen3-Familie)
  - **Reasoning-Aufwand** (`reasoning_effort`): none / low / medium / high,
    wird nur gesendet, wenn nicht „Server-Standard“ gewählt ist
  - Temperatur, Top P, max. Tokens (wie im Core, unter den erweiterten
    Einstellungen)
  - **Extra-Body (JSON)**: frei definierbare Felder, die in den Request
    gemergt werden (z. B. `top_k`, `min_p`)

Die Domain ist `llama_cpp_plus`. Die Integration läuft daher problemlos
**neben** der Core-Integration `llama_cpp`.

## Voraussetzungen

- Home Assistant **2026.12.1** oder neuer
- [HACS](https://hacs.xyz)
- `llama-server` mit OpenAI-kompatibler API unter `/v1`. Für die
  Thinking-Einstellung muss der Server Jinja-Chat-Templates verwenden (`--jinja`,
  in aktuellen Versionen Standard), damit `chat_template_kwargs` ausgewertet
  wird.

## Installation über HACS

1. In Home Assistant **HACS** öffnen.
2. Oben rechts im Drei-Punkte-Menü **Benutzerdefinierte Repositories** wählen.
3. Als Repository `https://github.com/matthiasharrer/ha-llama-cpp-plus`
   eintragen, als Typ **Integration** wählen und hinzufügen.
4. In HACS nach **llama.cpp Plus** suchen und herunterladen.
5. Home Assistant neu starten.

## Einrichtung

1. **Einstellungen → Geräte & Dienste → Integration hinzufügen →
   „llama.cpp Plus“**.
2. **URL**: Basis-URL des Servers inklusive `/v1`, z. B.
   `http://llama-swap.local:8080/v1`. Der **API-Schlüssel** ist optional (nur
   nötig, wenn llama-swap/llama-server einen verlangt).
3. **Modell** auswählen. Die Liste kommt von `/v1/models`, bei llama-swap also
   alle konfigurierten Modelle. Eigene Werte sind möglich.

Beim Einrichten werden automatisch zwei Subentries angelegt:

| Subentry | Entität | Standard |
|---|---|---|
| Konversationsagent | `conversation.<modell>` | Assist-API aktiv, Thinking = Modell-Standard |
| AI Task | `ai_task.<modell>_ai_task` | Thinking **aus** |

Weitere Konversationsagenten oder AI Tasks, auch mit anderen Modellen oder
Einstellungen, lassen sich über **Konversationsagent hinzufügen** bzw. **AI
Task hinzufügen** am Integrationseintrag anlegen. Bestehende Subentries
änderst du über das Zahnrad-Symbol (Neukonfiguration).

Optional kannst du den AI Task in den allgemeinen Systemeinstellungen als
Standard für KI-Vorschläge festlegen. In Aktionen gibst du ihn sonst wie unten
per `entity_id` an.

### Optionen je Subentry

| Option | Wirkung im Request |
|---|---|
| Thinking: Modell-Standard | nichts wird gesendet |
| Thinking: An / Aus | `"chat_template_kwargs": {"enable_thinking": true/false}` |
| Reasoning-Aufwand | `"reasoning_effort": "none" \| "low" \| "medium" \| "high"` (bei „Server-Standard“ nicht gesendet) |
| Empfohlene Modelleinstellungen aus | blendet Temperatur, Top P, max. Tokens und Extra-Body ein |
| Extra-Body (JSON) | JSON-Objekt, das in den Request-Body gemergt wird |

Zum Extra-Body:

- Er muss ein JSON-Objekt sein. `model`, `messages`, `stream`, `tools` und
  `response_format` sind verboten, weil die Integration diese Felder selbst
  setzt. Ungültige Eingaben werden schon im Formular abgelehnt.
- Die Thinking-Einstellung wird *über* den Extra-Body gelegt. Andere Schlüssel
  in `chat_template_kwargs` bleiben erhalten.
- Beispiel für Qwen3 ohne Thinking:

  ```json
  {"top_k": 20, "min_p": 0, "presence_penalty": 1.5}
  ```

### Reasoning und AI Task

Reasoning landet nie in einem AI-Task-Ergebnis:

- `reasoning_content` aus der Server-Antwort (normal und gestreamt) wird
  ignoriert.
- `<think>…</think>`-Blöcke, die der Server im Inhalt stehen lässt (z. B. mit
  `--reasoning-format none`), werden vor der Rückgabe bzw. vor dem JSON-Parsen
  entfernt.
- Liefert das Modell bei `structure` kein gültiges JSON, schlägt die Aktion mit
  einer klaren Fehlermeldung fehl.

## Beispiel: `ai_task.generate_data` mit `structure`

```yaml
action: ai_task.generate_data
data:
  task_name: Wetter-Zusammenfassung
  entity_id: ai_task.qwen3_8b_ai_task
  instructions: >-
    Fasse die Wettervorhersage für morgen in einem Satz zusammen und sag,
    ob ich einen Regenschirm brauche:
    {{ state_attr('weather.forecast_home', 'forecast') }}
  structure:
    zusammenfassung:
      description: Ein Satz zum Wetter von morgen
      required: true
      selector:
        text:
    regenschirm:
      description: Wird ein Regenschirm gebraucht?
      required: true
      selector:
        boolean:
response_variable: ergebnis
```

Danach steht das Ergebnis z. B. als `{{ ergebnis.data.zusammenfassung }}` und
`{{ ergebnis.data.regenschirm }}` zur Verfügung.

Ohne `structure` ist `ergebnis.data` einfach der Antworttext.

## Entwicklung

Die Tests laufen mit
[`pytest-homeassistant`](https://pypi.org/project/pytest-homeassistant/)
`2026.12.1`. Das ist der offizielle Nachfolger von
`pytest-homeassistant-custom-component`, dessen letzte Version nur bis Home
Assistant 2026.10 reicht. Benötigt wird Python 3.14.

```bash
uv venv -p 3.14
```

```bash
uv pip install -r requirements_test.txt
```

```bash
.venv/bin/python -m pytest
```

GitHub Actions prüft jeden Push mit hassfest, der HACS-Validierung und pytest.

## Herkunft und Lizenz

Dieses Projekt ist ein Fork der Home-Assistant-Core-Integration
[`llama_cpp`](https://github.com/home-assistant/core/tree/2026.12.1/homeassistant/components/llama_cpp)
(Codeowner im Core: allenporter). Die AI-Task-Plattform orientiert sich an
der Core-Integration `ollama`.

Wie Home Assistant steht dieses Projekt unter der
[Apache License 2.0](LICENSE.md). Es ist kein offizielles Projekt von Home
Assistant oder llama.cpp.
