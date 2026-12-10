# Primordial

A GPU-accelerated 2D emergent cellular life & multicellular morphogenesis simulation built in **Rust + `wgpu`**.

![Close-up Multicellular Tissue View](docs/closeup.png)

![Macro Multicellular Ecosystem View](docs/macro.png)

Every agent is a minimal living cell carrying a compact, mutable genome inside a continuous physical and chemical soup. There is no artificial fitness function and no hardcoded predator-prey game — bigger macro-cells, tissue adhesion, internal vascular ATP sharing, developmental gene differentiation, and multicellular body plans emerge directly from physics and thermodynamics running 100% on the GPU.

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **54,000 – 76,000 live cells + 27,000+ active tissue bonds + 512×512 chemical fields:** `3.62 ms/tick` (**276 ticks/sec**)
- **Single-cell soup baseline (30k–64k cells):** `1.21 ms/tick` (**826 ticks/sec**)

## Architecture (Phase 2 — Morphogenesis & Multicellularity)

- **100% GPU-Resident Compute Pipeline (`WGSL`):**
  - Uniform GPU spatial hash grid (`64 × 64` buckets, parallel counting sort + prefix sum) for $O(1)$ soft-body collisions and kin sensing across up to **131,072 cells**.
  - **Fixed-stride GPU Tissue Bond Graph** (up to 6 flexible spring-damper bonds per cell) with clonal parent-daughter adhesion at mitosis, race-free mutual-handshake kin cross-linking (forming closed rings, rosettes, and epithelial sheets), and mutated dispersal spore budding.
  - **Gap-Junction Vascular ATP Sharing:** Bonded cells pipe energy down concentration gradients across tissue bridges, enabling true division of labor between harvesting, swimming, and core storage cells.
  - **Developmental Gene Regulation & Morphogens:** Every cell in a multicellular body shares the exact same DNA and dynamically expresses its role (*Photosynthesis*, *Chemotrophy*, *Cilia/Motility*, *Core Storage / Cell Wall*) from its local bond topology and internal morphogen gradient.
  - **Kleiber-Law Size Scaling:** Genomes evolve cell size from tiny agile spores (`r ≈ 2.0`) up to giant energy-storing macro/stem cells (`r ≈ 9.5+`).
- **Darkfield / Fluorescence Microscope Renderer:**
  - Procedural organic membranes with Fresnel rim lighting, pulsing nuclei & vacuoles, undulating flagella on exposed swimmers, and luminous cytoplasmic bridges with animated ATP pulses flowing along the vascular network.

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
