# ExyNova — Verbindliche Nutzerpräferenzen (SSOT)

Dieses Dokument hält alle bereits verbindlich festgelegten Anforderungen aus dem Master Development Prompt (Abschnitt 37) fest, damit diese in Interviewrunden **nicht erneut abgefragt** werden.

| Bereich | Verbindliche Festlegung | Quelle |
|---|---|---|
| **Projektname** | **ExyNova** | Masterprompt §0, §37 |
| **Gesamtziel** | Universelles, modellunabhängiges, multimodales KI-Agenten-Harness mit eigenem Compute-SDK (kein bloßer Chatbot) | Masterprompt §0, §37 |
| **Plattformen** | **Windows 11 Pro (nativ, ohne WSL-Zwang)**, **Android**, Linux, Termux, CLI, lokaler API-Server, MCP | Masterprompt §2, §37 |
| **Zielgeräte** | Primär **Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580 / Xclipse 540 / ENN)** & **Dell Latitude 5530 (i5-1245U, 16 GB RAM)**; danach **OnePlus 6T (SD845/Adreno 630)**, **Raspberry Pi 400**, weitere PCs/Smartphones | Masterprompt §2, §37 |
| **Modelle** | Eigene Qwen-Modelle (inkl. Ziel Qwen3.5-4B), GGUF, lokale und externe Modelle | Masterprompt §7, §9.1, §37 |
| **Provider** | Custom Endpoints, Hugging Face, NVIDIA NIM, OpenRouter, BluesMinds, AgentRouter (unter Beachtung legitimer Client-Policies), weitere kostenlose & bezahlte Anbieter | Masterprompt §7.3–7.5, §37 |
| **Router** | Standardmäßig **regelbasiert**, optional **adaptiv lernend** (mit dynamischem Modellscore) | Masterprompt §8, §37 |
| **Autonomie** | Umschaltbar zwischen **Manuell**, **Hybrid** und **Autonom** (innerhalb autorisierter isolierter Umgebungen) | Masterprompt §24, §37 |
| **Hardwareprofile** | Geschwindigkeit (`speed`), Qualität (`quality`), Akkulaufzeit (`battery`) und adaptive Balance (`balanced`) | Masterprompt §8.2, §37 |
| **Oberfläche** | Einfacher Chatmodus (`Simple`), professioneller IDE-Modus (`Pro`), Multi-Agenten-Dashboard (`Swarm`) und kreative Studios (`Studio` / `Research`) | Masterprompt §26, §37 |
| **Kostenprofile** | Offline, kostenlos (`:free` / Free-Tiers), bestehende legitime Zugänge, feste Zusatzbudgets und flexible Kostenprofile | Masterprompt §23.5, §37 |
| **Werkzeuge** | Coding, Dateien, Terminal, Git, GitHub, Browser, Gerätebedienung (Android/Desktop), Vision, Audio/Musik, Video, MCP und Plugins | Masterprompt §10–19, §37 |
| **Gedächtnis** | Gesprächsverlauf, persönliche Präferenzen, Projekte, Problemlösungen und Trainingsdatenexport (mit striktem Secret-Redacting) | Masterprompt §18, §21, §37 |
| **Alleinstellungsmerkmale** | Adaptive Hardwareverteilung, Multi-Agenten-System, automatische Modellwahl, Test-getriebene Selbstoptimierung (`ExyNova Bench`), Agentenübergabe (`Time Machine` / `Handoff`), Offline-first, Trainingspipeline, Live-Hardwaremonitor | Masterprompt §23, §37 |
| **Lizenz- & Legal-Grenzen** | **Keine GPL/AGPL-Abhängigkeiten**; keine Cookie-Extraktion, kein Header-/Client-Spoofing, keine Quota-/CAPTCHA-/SELinux-Umgehung; TradeOra/SpreadWerk strikt im **`PAPER_ONLY`**-Modus | Masterprompt §0, §20, §25 |
| **Arbeits- & Kommunikationsstil** | Verständliches Deutsch ohne unnötiges Fachchinesisch bei Nutzerfragen (`Entscheidung NNN`-Format, 1–3 Fragen/Runde); keine Fake-/Mock-Messwerte | Masterprompt §1, §4.1; `AGENTS.md` |
