# Primordial

A GPU-accelerated 2D emergent cellular life & multicellular morphogenesis simulation inside a **sealed circular glass Petri dish**, built in **Rust + `wgpu`**.

![Full Sealed Glass Petri Dish](docs/macro.png)

![Close-up Multicellular Tissue View](docs/closeup.png)

Every agent is a minimal living cell carrying a compact, mutable genome inside a closed physical and chemical Petri dish. **Light is the only external input** — total carbon/matter inside the glass dish is strictly conserved and cycles continuously between **Inorganic Minerals (CO₂)**, **Living Biomass**, and **Organic Detritus**. Bigger macro-cells, tissue adhesion, internal vascular ATP sharing, developmental gene differentiation, and multicellular body plans emerge directly from physics and thermodynamics running 100% on the GPU.

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **Sealed Petri Dish (30k – 42k live cells + 18,000+ active tissue bonds + 512×512 closed-mass diffusion):** `2.02 ms/tick` (**495 ticks/sec**)
- **Heavy multicellular stress test (54k – 76k cells + 27k bonds):** `3.62 ms/tick` (**276 ticks/sec**)

## Architecture (Sealed Circular Petri Dish & Morphogenesis)

- **Closed-Dish Conservation of Matter (No Infinite Nutrient Wells):**
  - Exact symmetric pairwise diffusion with reflective Neumann boundaries at the curved glass Petri dish rim — zero mass leaks out, zero magic evaporation, zero nutrient vents.
  - **Autotrophs (Photosynthesis):** Light + Inorganic Minerals → Living Biomass.
  - **Respiration & Lysis:** Cellular upkeep returns carbon to Inorganic Minerals; cell death returns 100% of remaining biomass to Organic Detritus.
  - **Decomposers (Chemotrophy):** Organic Detritus → Living Biomass + recycled Inorganic Minerals.
- **100% GPU-Resident Compute Pipeline (`WGSL`):**
  - Uniform GPU spatial hash grid (`64 × 64` buckets, parallel counting sort + prefix sum) for $O(1)$ soft-body collisions inside the circular glass wall across up to **131,072 cells**.
  - **Fixed-stride GPU Tissue Bond Graph** (up to 6 flexible spring-damper bonds per cell) with clonal parent-daughter adhesion at mitosis, race-free mutual-handshake kin cross-linking, and mutated dispersal spore budding.
  - **Gap-Junction Vascular ATP Sharing** & **Developmental Gene Regulation** (same DNA expresses *Photosynthesis*, *Chemotrophy*, *Cilia/Motility*, or *Core Storage* from bond topology and morphogen gradients).
- **Darkfield Glass Petri Dish Renderer:**
  - Borosilicate glass rim with lamp-angled specular glints, inner liquid meniscus, unrestricted full zoom-out to frame the whole dish on the microscope stage, and glowing internal cytoplasmic bridges with animated ATP pulses.

## Running

```bash
cargo run --release
```

### Controls
- **Left-Mouse Drag:** Pan microscope slide
- **Scroll Wheel:** Smooth zoom (macro reef down to a single nucleus & cytoplasmic bridge)
- **Click Cell:** Inspect live gene-regulated role, body-plan DNA, and highlight the entire multicellular organism
- **🔬 Find Biggest Organism:** Jump straight to the largest emergent multicellular structure currently alive
- **Right-Mouse Drag:** Petri brush (*Nutrients*, *Toxin*, *Light Pulse*, *Purify*)
- **Space:** Pause / Resume · **1–4:** Switch microscope lens (*Microscope*, *Soup*, *Roles*, *ATP Flow*) · **H:** Toggle HUD

### Headless GPU Benchmark & Snapshot Mode

```bash
cargo run --release -- --bench 3000 --initial 18000 --screenshot docs/macro.png --closeup docs/closeup.png
```

## Roadmap

- **Phase 1 (Done):** GPU spatial-hashed protocells, chemical fields, strict metabolism, mutable DNA, darkfield microscope renderer.
- **Phase 2 (Current):** Tissue bonds, kin cross-linking, vascular ATP sharing, morphogen signaling, developmental gene differentiation, giant macro-cells, and spore budding.
- **Phase 3 (Next):** Contractile muscle/wave actuation across tissue, layered chemistry ($O_2 / CO_2$, osmosis), environmental cycles, and phylogenetic lineage trees.

## License

MIT
