# Primordial

A GPU-accelerated 2D emergent cellular life simulation built in **Rust + `wgpu`**.

![Close-up Microscope View](docs/closeup.png)

![Macro Ecosystem View](docs/macro.png)

Every agent is a minimal living cell carrying a compact, mutable genome inside a continuous physical and chemical soup. There is no artificial fitness function — survival, metabolism, predation, chemotaxis, phototaxis, and open-ended evolution emerge directly from thermodynamics and physics running 100% on the GPU.

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **30,000 – 64,000 live cells + 512×512 chemical fields:** `1.21 ms/tick` (**826 ticks/sec**)
- **80,000 – 92,000 live cells + 512×512 chemical fields:** `3.11 ms/tick` (**322 ticks/sec**)

## Architecture (Phase 1 — First Living Soup)

- **100% GPU-Resident Compute Pipeline (`WGSL`):**
  - Uniform GPU spatial hash grid with parallel counting sort + Blelloch prefix sum for $O(1)$ neighbor queries across 100,000+ cells.
  - Continuous `512 × 512` double-buffered chemical fields (drifting sunlight pools, dissolved nutrients, pheromones, metabolic waste/toxins).
  - Race-free GPU free-list allocator for real-time mitosis (cell division with Gaussian DNA mutation) and lysis (death recycling energy back into nutrients).
  - Zero CPU↔GPU copies per frame: simulation storage buffers bind straight into the microscope renderer.
- **Mutable Genome & Sensor-Motor Micro-Brain:**
  - Normalized metabolic budget: *Photosynthesis*, *Chemotrophy (Scavenging)*, *Predation*, and *Membrane Armor*.
  - Evolvable morphology & life-history traits: *Motility*, *Division Threshold*, *Mutation Rate*, and *Kin Signature*.
  - Gradient-sensing reflex weights for light, nutrients, pheromones, and neighbors.
- **Darkfield / Fluorescence Microscope Renderer:**
  - Procedural organic membranes with Fresnel rim illumination, pulsing nuclei/organelles, swimming flagellum shimmer, caustic light pools, and interactive `egui` microscope controls.

## Running

```bash
cargo run --release
```

### Controls
- **Drag (Left Mouse):** Pan microscope slide
- **Scroll Wheel:** Smooth zoom (macro ecosystem down to a single cell)
- **Click Cell:** Inspect live DNA, energy, and lineage (double-click or toggle Follow to track)
- **Right Mouse Drag:** Paint dissolved nutrients / spawn soup (configurable brush in HUD)
- **Space:** Pause / Resume
- **1–4:** Switch microscope lens (*Microscope*, *Chemical Soup*, *Niche/Diet*, *Energy*)

### Headless GPU Benchmark & Snapshot Mode

```bash
# Run 2,000 GPU ticks and save macro + close-up microscope renders
cargo run --release -- --bench 2000 --screenshot macro.png --closeup closeup.png
```

## Roadmap

- **Phase 1 (Current):** GPU spatial-hashed protocells, chemical fields, strict metabolism, mutable DNA, mitosis/lysis, darkfield microscope renderer.
- **Phase 2:** Cell-to-cell adhesion bonds, energy sharing across linked cells, gene-regulated multicellular differentiation, and contractile tissue.
- **Phase 3:** Deeper layered chemistry ($O_2 / CO_2$, osmosis, cell walls), environmental cycles, horizontal gene transfer, and phylogenetic trees.

## License

MIT
