# Evolution — Causal World Simulator TODO

## Built ✓

### Scenario simulator (named-actor engine)
- [x] `generate_scenario.py` — LLM-assisted scenario design with approval/feedback loop
- [x] `run_scenario.py` — N-generation cascade simulation (console)
- [x] `run_fork.py` — fork/compare 2–5 branches with divergence analysis
- [x] `run_tui.py` — Textual TUI (scenario picker, live causal tree, actor inspector, fork comparison)
- [x] `scenario/cascade.py` — BFS cause-effect waterfall engine
- [x] `scenario/actor_agent.py` — LLM decision engine with prompt caching
- [x] `scenario/memory.py` — actor memory (permanent existential + decaying normal)
- [x] `scenario/population_bridge.py` — biological population feedback loop
- [x] `scenario/models.py` — `PopulationState` + `Actor.population`
- [x] `scenario/observer.py` — observer pattern (ConsoleObserver, TuiObserver, NullObserver)
- [x] `scenario/fork.py` — fork spec parser, branch runner, divergence analysis
- [x] `scenario/intervene.py` — mid-run event injection with LLM suggestions
- [x] `scenario/summary.py` — generation + final narrative summaries
- [x] `display/formatters.py` — shared string builders (plain + Rich markup)
- [x] `display/comparison.py` — fork comparison renderers

### Evolutionary simulator (population genetics)
- [x] `core/world.py` — 13-step generational tick pipeline
- [x] `core/selection.py` — fitness-based survival, reproductive success, generational_step
- [x] `core/rules.py` — FitnessProfile, WorldRules, archetypes, trait correlations
- [x] `core/generate.py` — population seeding with trait stat models
- [x] `core/reproduction.py` — crossover, heritability, fitness scoring
- [x] `core/social.py` — kin selection, Hamilton's rule
- [x] `core/lineage.py` — ancestry tracking, genetic diversity

---

## In Progress 🔨

_(nothing — all planned features built)_

---

## Next Up 📋

### Scenario library
- [ ] `scenarios/no_ww1.json` — Franz Ferdinand survives; 4 actors (Austria, Germany, France, Russia)
- [ ] `scenarios/cold_war_hot.json` — Cuban Missile Crisis escalates
- [ ] `scenarios/rome_survives.json` — Western Empire stabilises 476 AD
- [ ] `scenarios/dinosaurs.json` — Asteroid misses; Cretaceous fauna persists
- [ ] `scenarios/ai_race.json` — Three AI companies race for AGI

### Web viewer
- [ ] `web/observer.py` — SseObserver implementing SimulationObserver
- [ ] `web/app.py` — Flask SSE endpoints (start run, stream events, load saved)
- [ ] `web/templates/index.html` — SPA layout
- [ ] `web/static/simulation.js` — D3 causal tree, actor panel, generation scrubber
- [ ] `run_web.py` — entry point

### Quality
- [ ] Tests for cascade engine, memory decay, fork parser, population bridge
- [ ] Seed control (`--seed N`) for reproducible runs
- [ ] README.md with architecture diagram and quick-start

---

## Deferred / Ideas 💡

- Cross-scenario inheritance (actors from scenario A seed scenario B)
- Adversarial mode (two actors with opposing goals optimize decisions)
- SQLite backend for aggregate stats across many runs
- Outcome prediction meta-model (given actor traits, forecast final relationships)
