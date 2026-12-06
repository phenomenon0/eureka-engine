// ec_recipes.c — Photoreal Prompt Libraries, Recipes & Universal ComfyUI Importer
#define _POSIX_C_SOURCE 200809L
#include "ec_recipes.h"
#include "ec_json.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define json_esc(src, dst, cap) ec_json_esc((src), (dst), (cap))

static const ec_recipe_t BUILTIN_RECIPES[] = {
  // --- Flagship Z-Image-Turbo 6.15B + Museum LoRAs & FLUX.2-klein Base/Distilled (12) ---
  {
    "zimage-arthouse-portrait", "Arthouse 35mm Film Portrait (Z-Image 6B)", "Portrait", "image",
    "bsArthouse, candid 35mm arthouse cinema still of a young Kazakh woman in an embroidered wool coat standing by a rain-streaked train window across golden steppe twilight, natural unretouched skin texture, subtle Kodak Vision3 500T halation, Cooke Panchro 50mm f/2, quiet poetic gaze",
    "Z-Image-Turbo 6B · bsArthouse LoRA · 8 steps", "z_image_turbo_bf16", "zimage-arthouse-cinema", 0.65f, 896, 1152, 8, 1988, 1
  },
  {
    "zimage-magnum-documentary", "Magnum Photojournalism — Raw Realism", "Documentary", "image",
    "Realism, candid Magnum documentary photograph of a Kyoto ceramic master shaping stoneware clay beside a sunlit wooden shoji window, authentic wrinkles and clay-dusted hands, unposed natural light, Leica M11 35mm Summilux f/2, organic film grain, zero studio polish",
    "Z-Image-Turbo 6B · Realism LoRA · 8 steps", "z_image_turbo_bf16", "zimage-realism-cc12m", 0.65f, 896, 1152, 8, 1042, 1
  },
  {
    "zimage-technicolor-cinema", "1950s 3-Strip Technicolor Cinema Still", "Cinema", "image",
    "t3chnic4lly, lush 3-strip Technicolor 35mm cinema still of a vintage crimson convertible parked outside a rain-slicked neon diner at midnight, rich velvety shadows, emerald and amber dye-transfer color density, anamorphic lens flare, theatrical tungsten key light",
    "Z-Image-Turbo 6B · Technicolor LoRA · 8 steps", "z_image_turbo_bf16", "zimage-technically-color", 0.55f, 1280, 720, 8, 1954, 1
  },
  {
    "zimage-old-master-oil", "Old Master Chiaroscuro Oil Painting", "Fine Art", "image",
    "class1cpa1nt, full-bleed oil painting of a glass decanter, sliced blood oranges, and tarnished silver goblet on a dark walnut table, soft north-window sidelight, rich umber chiaroscuro shadows, warm ochre highlights, visible impasto brushwork",
    "Z-Image-Turbo 6B · Classic Painting LoRA · 8 steps", "z_image_turbo_bf16", "zimage-classic-painting", 0.58f, 896, 1152, 8, 1665, 1
  },
  {
    "flux2-base-fine-art-28", "FLUX.2 Base 4B — 28-Step CFG-Zero* Editorial", "Fine Art", "image",
    "Macro editorial still life of crisp freshly printed commemorative currency notes fanned across dark brushed walnut desk under raking architect desk lamp light, razor-sharp intaglio guilloche engraving micro-detail, tactile cotton-linen paper fibers, Phase One IQ4 120mm macro f/5.6",
    "FLUX.2-klein-base-4B · 28 steps · CFG 4.0", "flux2_klein_base_4b_bf16", "", 0.0f, 1024, 1024, 28, 2026, 1
  },
  {
    "editorial-portrait-85mm", "Editorial Portrait — 85mm f/1.4", "Portrait", "image",
    "Candid editorial portrait of a weathered ceramic artist in a sunlit Kyoto workshop, natural window sidelight catching dust motes and fine skin texture, shot on Hasselblad X2D 100C, 85mm f/1.4, shallow depth of field, Kodak Portra 400 color science, authentic candid expression, photorealistic",
    "Hasselblad X2D · 85mm f/1.4 · Portra 400", "flux2_klein_4b_bf16", "", 0.8f, 896, 1152, 4, 1042, 1
  },
  {
    "tokyo-rain-automotive", "Automotive Night Rain — Tokyo 35mm", "Automotive", "image",
    "A cinematic 35mm photograph of a crimson Ferrari F40 parked on a rain-slicked neon Tokyo alley at midnight, crisp wet asphalt reflections of kanji signs, mist rising from warm engine vents, anamorphic lens flare, shot on Leica SL3 35mm f/1.4, Cinestill 800T grain, photorealistic, ultra detailed",
    "Leica SL3 · 35mm f/1.4 · Cinestill 800T", "z_image_turbo_bf16", "", 0.0f, 1152, 896, 8, 42, 1
  },
  {
    "architectural-brutalist", "Architectural Monograph — 24mm Tilt-Shift", "Architecture", "image",
    "Architectural photography of a serene concrete and cedar pavilion cantilevered over a misty Norwegian fjord at dawn, crisp rectilinear verticals, calm mirror water reflections, warm interior tungsten glow contrasting cool blue twilight, shot on Phase One IQ4 24mm tilt-shift f/8, magazine editorial",
    "Phase One IQ4 · 24mm Tilt-Shift f/8", "z_image_turbo_bf16", "", 0.0f, 1152, 896, 8, 2026, 1
  },
  {
    "luxury-watch-macro", "Luxury Product Macro — 100mm Studio", "Product", "image",
    "Commercial macro studio photograph of a brushed titanium mechanical chronograph watch resting on wet dark slate, dramatic sculpted rim lighting from overhead strip softbox, sapphire crystal anti-reflective glint, microscopic gear detail, shot on Canon R5 100mm macro f/5.6, focus stacked, photorealistic",
    "Canon R5 · 100mm Macro f/5.6 · Strip Softbox", "flux2_klein_4b_bf16", "", 0.8f, 1024, 1024, 4, 777, 1
  },
  {
    "leica-street-doc", "Street Documentary — Rainy Paris 50mm", "Street", "image",
    "Timeless street documentary photograph of a jazz saxophonist under a warm glowing Paris cafe awning during a light evening rain, wet cobblestones, subtle motion blur of passing umbrellas, Leica M11 50mm Summilux f/1.4, authentic film grain, candid human moment",
    "Leica M11 · 50mm Summilux f/1.4", "z_image_turbo_bf16", "zimage-realism-cc12m", 0.55f, 1152, 896, 8, 314, 1
  },
  {
    "scifi-cinema-still", "Cinema Sci-Fi Film Still — 65mm IMAX", "Cinema", "image",
    "Anamorphic 65mm film still of a lone astronaut walking across an obsidian volcanic plain under two pale crescent moons, subtle dust storm catching amber helmet visor lights, Denis Villeneuve cinematography, atmospheric scale, muted naturalistic palette, shot on ARRI Alexa 65",
    "ARRI Alexa 65 · Prime DNA 40mm · Naturalistic", "z_image_turbo_bf16", "zimage-arthouse-cinema", 0.55f, 1280, 720, 8, 2049, 1
  },
  {
    "typography-poster-swiss", "Swiss Editorial Poster — Bold Typography", "Design", "image",
    "Minimalist International Typographic Style architectural exhibition poster on textured heavyweight cotton paper, bold black Helvetica headline 'EUREKA 2026' aligned to crisp Swiss grid, burnt vermilion geometric accent circle, raking gallery spotlight, studio photograph",
    "Z-Image-Turbo 6B · Swiss Typography · 8 steps", "z_image_turbo_bf16", "", 0.0f, 896, 1152, 8, 1968, 1
  },
  // --- Expanded Multi-Architecture Image Models (FLUX.1, SD 3.5 MMDiT-X, Qwen-Image, Sana Linear) ---
  {
    "flux1-dev-editorial-35mm", "FLUX.1-dev 12B — 19+38 MMDiT Cinema Portrait", "Portrait", "image",
    "Candid 35mm Leica M11 photograph of an architect sketching blueprints inside a sunlit Nordic timber studio, natural dust motes, authentic skin texture, Kodak Portra 400 color science, shallow f/1.4 bokeh",
    "FLUX.1-dev (19+38 MMDiT) · 20 steps · CFG 3.5", "flux1_dev_bf16", "", 0.0f, 1024, 1024, 20, 1971, 1
  },
  {
    "flux1-schnell-4step-turbo", "FLUX.1-Schnell 12B — 4-Step Distilled Ultra-Fast", "Editorial", "image",
    "Crisp medium-format architectural photograph of a glass conservatory filled with rare ferns under dramatic overcast Nordic skylight, fine botanical leaf veins, natural film tonality, Hasselblad 80mm f/2.8",
    "FLUX.1-Schnell (4-Step Distilled MMDiT) · Zero CFG", "flux1_schnell_bf16", "", 0.0f, 1024, 1024, 4, 1994, 1
  },
  {
    "sd35-large-mmditx-arch", "SD 3.5 Large MMDiT-X — Dual-Attn Architecture", "Architecture", "image",
    "Sun-drenched modernist limestone museum atrium with monumental curved skylight casting crisp geometric light ribs across travertine floor, architectural digest photography, 24mm tilt-shift f/8",
    "SD 3.5 Large MMDiT-X · Dual Img Attn + QK-Norm", "sd35_large_mmditx_bf16", "", 0.0f, 1024, 1024, 28, 3501, 1
  },
  {
    "qwen-image-msrope-poster", "Qwen-Image MMDiT — MSRoPE Bilingual Typography", "Design", "image",
    "Gallery exhibition poster photograph with crisp bilingual typography 'EUREKA FRONTIER / 2026' embossed on heavy archival rag paper, brushed brass caliper beside warm morning shadow",
    "Qwen-Image (MSRoPE 2D+Text MMDiT) · 24 steps", "qwen_image_bf16", "", 0.0f, 1024, 1024, 24, 2026, 1
  },
  {
    "sana-linear-4k-fast", "Sana Linear-DiT 1.6B — 32x DC-AE Ultra-Fast", "Landscape", "image",
    "Sweeping alpine sunrise over jagged Dolomites limestone spires shrouded in translucent gold mist, razor-sharp distant mountain ridges, medium format digital landscape photograph",
    "Sana Linear-Attn + Mix-FFN · 32x DC-AE · 16 steps", "sana_1600m_linear_bf16", "", 0.0f, 1024, 1024, 16, 1600, 1
  },
  {
    "flux2-kontext-edit-relight", "FLUX.2-Kontext — Identity-Locked Relight & Edit", "Image Edit", "image",
    "Relight the subject seamlessly with warm golden-hour rim light from camera left and soft cool twilight fill while preserving exact facial identity, clothing folds, and background perspective, Kodak Portra 400 color science, 85mm f/1.4",
    "FLUX.2-Kontext Edit · UniPC 12 steps · Dynamic Time-Shift", "flux2_klein_4b_bf16", "flux2-consistence-edit-4b", 0.85f, 1024, 1024, 12, 2048, 1
  },
  // --- Cinema Video (Wan 2.2 TI2V-5B + HunyuanVideo 3D MMDiT + CogVideoX Expert-AdaLN) ---
  {
    "cinema-video-dolly", "720p24 Cinema — 35mm Orbital Dolly", "Video", "video",
    "Slow cinematic 35mm orbital camera dolly around a rain-beaded vintage bronze astrolabe glowing softly by candlelight inside an observatory, smooth temporal continuity, shallow focus pull, warm practical tungsten key light, BT.709 24fps",
    "Wan 2.2 TI2V-5B · 1280x704 24fps · 30 steps", "wan2.2_ti2v_5b_fp16", "", 0.0f, 1280, 704, 30, 303, 1
  },
  {
    "wan22-hstoric-35mm", "HSToric 1970s 35mm Film — Iceland Coast", "Video", "video",
    "HST style HD film, sweeping low-altitude aerial camera gliding along wet black volcanic basalt sea cliffs in Iceland at golden sunset, turquoise North Atlantic surf crashing in slow motion, delicate sea mist catching warm amber light, 35mm Kodak film grain",
    "Wan 2.2 TI2V-5B · HSToric Color LoRA · 24fps", "wan2.2_ti2v_5b_fp16", "wan22-hstoric-color-5b", 0.85f, 1280, 704, 30, 42, 1
  },
  {
    "tokyo-neon-i2v-rain", "Neon Alley Rain — Start-Frame I2V", "Video I2V", "video",
    "Subtle living motion from start frame: shimmering rain streaks falling across glowing Tokyo alley neon signs, steam drifting softly from street grate, wet pavement reflections rippling gently, slow cinematic push-in",
    "Wan 2.2 TI2V-5B · I2V Anchor · 24fps", "wan2.2_ti2v_5b_fp16", "", 0.0f, 1280, 704, 30, 808, 1
  },
  {
    "morph-flf2v-bridge", "Start -> End Morph Transition (FLF2V)", "Video FLF2V", "video",
    "Fluid continuous camera glide seamlessly transitioning from opening frame composition into closing frame geometry, physically coherent lighting evolution, smooth optical flow, zero jump cuts, cinema 35mm",
    "Wan 2.2 TI2V-5B · First+Last Frame FLF2V", "wan2.2_ti2v_5b_fp16", "", 0.0f, 832, 480, 30, 515, 1
  },
  {
    "seamless-ambient-loop", "Locked-Tripod Living Cinemagraph — Tea Steam", "Video Loop", "video",
    "Hypnotic locked-off tripod cinemagraph of delicate white steam curling upward from a handcrafted black stoneware matcha bowl on a rain-misted cypress windowsill, calm Zen morning light, subtle atmospheric motion",
    "Wan 2.2 TI2V-5B · Cinemagraph LoRA · 24fps", "wan2.2_ti2v_5b_fp16", "wan22-cinemagraph-5b", 0.85f, 704, 704, 24, 108, 1
  },
  {
    "vertical-reel-fashion", "Vertical 9:16 Editorial Fashion Reel", "Video Vertical", "video",
    "Vertical 9:16 fashion film of silk trench coat billowing in golden hour wind on a brutalist Milan rooftop, medium telephoto 85mm tracking shot, natural film grain, editorial cinema",
    "Wan 2.2 TI2V-5B · 704x1280 Vertical 24fps", "wan2.2_ti2v_5b_fp16", "", 0.0f, 704, 1280, 28, 916, 1
  },
  {
    "hunyuan-video-3d-cinema", "HunyuanVideo 13B — 20+40 Dual+Single 3D MMDiT", "Video", "video",
    "Anamorphic 35mm cinema tracking shot following a vintage steam locomotive crossing a mist-veiled Scottish highland stone viaduct at dawn, billowing white plumes, golden sidelight, 24fps",
    "HunyuanVideo (3D RoPE MMDiT) · 1280x720 24fps", "hunyuan_video_bf16", "", 0.0f, 1280, 720, 30, 8801, 1
  },
  {
    "cogvideox-5b-adaln-motion", "CogVideoX-5B — 3D Expert-AdaLN Fluid Physics", "Video", "video",
    "High-speed macro cinema shot of molten amber glass being spun and shaped by a master Murano glassblower, glowing incandescent reflections, smooth fluid motion continuity, 24fps",
    "CogVideoX-5B (3D Expert-AdaLN DiT) · 720x480", "cogvideox_5b_bf16", "", 0.0f, 720, 480, 28, 5001, 1
  },
  {
    "wan22-flf2v-i2v-cinema", "Wan 2.2 FLF2V / I2V — Anchored Cinema Dolly Bridge", "Video FLF2V", "video",
    "Continuous 35mm Steadicam glide bridging opening I2V anchor frame to closing target composition with physically consistent parallax, smooth specular water reflections, and zero temporal flicker, BT.709 24fps",
    "Wan 2.2 TI2V-5B · FLF2V/I2V · DPM++ 2M 16 steps", "wan2.2_ti2v_5b_fp16", "wan22-hstoric-color-5b", 0.75f, 1280, 704, 16, 2216, 1
  },
  {
    "ltx23-audio-to-video-sync", "LTX-2.3 Audio-to-Video — Synchronized Dual-Stream A/V", "Video A/V", "video",
    "Synchronized audiovisual performance of a jazz drummer playing brushed snare and ride cymbal inside a dimly lit Tokyo vinyl lounge, drumsticks striking bronze cymbals in exact millisecond beat sync with crisp stereo room acoustics, 35mm cinema 24fps",
    "LTX-2.3 Dual-Stream A/V · Bidir Cross-Attn · UniPC 16 steps", "ltx2_5_dual_av_bf16", "", 0.0f, 1280, 704, 16, 2308, 1
  },
  {
    "mochi1-asymmdit-cinema-30fps", "Mochi-1 AsymmDiT 10B — Fluid 30fps Motion Cinema", "Video", "video",
    "Sweeping 30fps tracking shot of a translucent bioluminescent jellyfish pulsing gracefully through deep midnight indigo ocean currents, delicate trailing tentacles catching caustic shafts of moonlight, macro underwater cinema",
    "Mochi-1 AsymmDiT 10B · 30fps · UniPC 16 steps", "mochi1_asymmdit_bf16", "", 0.0f, 848, 480, 16, 3001, 1
  },
  {
    "wan22-vace-depth-control", "Wan 2.2 VACE Control — Depth & Motion-Guided Video", "Video Control", "video",
    "Depth-locked and motion-conditioned architectural dolly glide through a sunlit concrete museum gallery with geometric shadows sliding smoothly across limestone columns, crisp rectilinear geometry, BT.709 24fps",
    "Wan 2.2 VACE Control Branch + MoE · DPM++ 2M 16 steps", "wan2.2_vace_control_bf16", "", 0.0f, 1280, 704, 16, 2244, 1
  },
  // --- 3D Assets (TRELLIS.2 1.3B + 1024px Telephoto Softbox Ref + Taubin + COLOR_0 PBR) (4) ---
  {
    "hero-3d-prop", "3D Hero PBR Prop — Espresso Machine", "3D Asset", "3d",
    "Hand-crafted brushed brass and matte charcoal ceramic lever espresso machine with pressure gauge and walnut portafilter handle, clean watertight silhouette, crisp industrial bevels",
    "TRELLIS.2 1.3B · COLOR_0 PBR GLB + 3DGS PLY", "trellis2_ss_flow_1.3b_bf16", "", 0.0f, 1024, 1024, 14, 77, 1
  },
  {
    "ceramic-teapot-3d", "Sculptural Porcelain Teapot — 3D Asset", "3D Asset", "3d",
    "Sculptural celadon-glazed stoneware teapot with graceful curved spout and bent smoked bamboo handle, tactile ceramic glaze sheen, clean sculptural proportions",
    "TRELLIS.2 1.3B · COLOR_0 Ceramic PBR", "trellis2_ss_flow_1.3b_bf16", "", 0.0f, 1024, 1024, 14, 777, 1
  },
  {
    "scifi-mecha-helmet-3d", "Hard-Surface Sci-Fi Pilot Helmet — 3D", "3D Game", "3d",
    "Hard-surface sci-fi orbital pilot helmet in weathered brushed titanium and dark amber visor glass, recessed mechanical vents, symmetric industrial design",
    "TRELLIS.2 1.3B · CAD Hard-Surface LoRA", "trellis2_ss_flow_1.3b_bf16", "trellis2-hardsurface-cad-lora", 0.85f, 1024, 1024, 16, 2099, 1
  },
  {
    "midcentury-chair-3d", "Mid-Century Walnut Lounge Chair — ArchViz", "3D Furniture", "3d",
    "Danish mid-century sculpted oiled walnut lounge chair with saddle tan leather cushion, clean tapered legs, gallery furniture design",
    "TRELLIS.2 1.3B · ArchViz PBR GLB", "trellis2_ss_flow_1.3b_bf16", "", 0.0f, 1024, 1024, 14, 1958, 1
  },
  // --- Studio Music (ACE-Step 1.5 SFT 32-Step & Turbo 8-Step + FP32 Oobleck + -13.5 LUFS Master) (6) ---
  {
    "acestep-sft-cinema-score", "ACE-Step SFT 32-Step — Analog Cinema Score", "Music Master", "music",
    "cinematic analog film score, warm Moog Sub 37 bassline, intimate felt grand piano, lush Juno-106 pad harmonies, expressive solo cello, crisp brushed jazz kit, wide analog console mix, 118 BPM, D minor",
    "ACE-Step 1.5 SFT · 32 steps · CFG 3.5 · -13.5 LUFS", "acestep_v15_sft_bf16", "", 0.0f, 0, 0, 32, 101, 1
  },
  {
    "acestep-sft-ambient-dream", "Ambient Dreamscape — SFT + Ambient LoRA", "Music Ambient", "music",
    "ambient dreamscape, ethereal tape-loop synth pads, distant felt piano harmonics, subtle modular shimmer reverb, deep warm sub-drone, late-night Nordic cinema atmosphere, 82 BPM, A minor",
    "ACE-Step 1.5 SFT · Ambient Dream LoRA · 32 steps", "acestep_v15_sft_bf16", "acestep-ambient-dream", 0.80f, 0, 0, 32, 820, 1
  },
  {
    "kyoto-lofi-jazzhop", "Kyoto Rain Lo-Fi Jazzhop — Rhodes & Vinyl", "Music", "music",
    "warm dusty lo-fi jazz hip-hop, mellow Fender Rhodes seventh chords, upright walking bass, swung boom-bap acoustic snare with gentle rain ambience, intimate analog tape saturation, 88 BPM, F major",
    "88 BPM · F major · FP32 Oobleck Master", "acestep_v15_sft_bf16", "", 0.0f, 0, 0, 28, 880, 1
  },
  {
    "indie-vocal-anthem", "Indie Dream-Pop Song — Female Vocals", "Music Vocals", "music",
    "shimmering indie dream-pop anthem, airy female lead vocals, jangly chorus electric guitar arpeggios, punchy live acoustic drums, warm analog synth pads, driving bassline, 118 BPM, A major",
    "118 BPM · A major · Vocal + Instrumental", "acestep_v15_sft_bf16", "", 0.0f, 0, 0, 32, 404, 1
  },
  {
    "berlin-melodic-techno", "Berlin Melodic Techno — Warehouse 132 BPM", "Music Club", "music",
    "hypnotic Berlin melodic techno, deep rolling sub-bass, punchy TR-909 kick and crisp offbeat hi-hats, evolving Prophet-6 arpeggiator with cavernous reverb tail, tension build and drop, 132 BPM, C minor",
    "132 BPM · C minor · 8-Step Turbo Club Mix", "acestep_v15_turbo_bf16", "", 0.0f, 0, 0, 8, 132, 1
  },
  {
    "afrobeats-amapiano-groove", "Afrobeats & Amapiano — Log Drum Groove", "Music Groove", "music",
    "modern Afrobeats Amapiano fusion, bouncy deep log drum bassline, silky electric guitar riffs, shakers and crisp rimshots, lush Rhodes chords, sunlit Lagos rooftop summer energy, 112 BPM, E minor",
    "112 BPM · E minor · Naija Legacy LoRA", "acestep_v15_turbo_bf16", "acestep-afro-amapiano-nf4", 0.85f, 0, 0, 8, 112, 1
  },
  {
    "stable-audio-open-foley-44k", "Stable Audio Open DiT — 44.1kHz Stereo Foley & SFX", "Audio SFX", "music",
    "crisp binaural field recording of heavy autumn rain pattering on a cedar cabin roof with distant rolling thunder, crackling hearth embers, and delicate wind chimes, 44.1kHz stereo Oobleck Snake master",
    "Stable Audio Open 1D DiT · GPU Snake Vocoder · 16 steps", "stable_audio_open_bf16", "", 0.0f, 0, 0, 16, 4410, 1
  },
  // --- Wave 4 Frontier Models: HiDream-I1 MoE, Cosmos-Predict2, Chroma/FLUX-Krea & SeedVR2 (4) ---
  {
    "hidream-i1-moe-photoreal", "HiDream-I1-Dev MoE — Editorial Architecture", "Image MoE", "image",
    "brutalist travertine cliffside villa cantilevered over calm turquoise Mediterranean cove at golden hour, warm interior architectural lighting, crisp shadows, natural film grain, ultra-sharp editorial photography",
    "HiDream-I1-Dev Sparse-MoE MMDiT · UniPC 16 steps", "hidream_i1_dev_bf16", "", 0.0f, 1024, 1024, 16, 1101, 1
  },
  {
    "cosmos-predict2-world-sim", "Cosmos-Predict2 — Autonomous Robotics World Sim", "Video World", "video",
    "first-person industrial robotics workbench where a dual-arm dexterous manipulator folds a linen cloth smoothly under overhead softbox lighting, physically consistent cloth dynamics, crisp reflections",
    "NVIDIA Cosmos-Predict2 3D World DiT · Causal3D VAE · 24fps", "cosmos_predict2_video_bf16", "", 0.0f, 1280, 704, 16, 2026, 1
  },
  {
    "chroma-flux-krea-editorial", "Chroma / FLUX-Krea — Raw 35mm Street Portrait", "Image Editorial", "image",
    "candid 35mm Leica M11 street portrait of a violin luthier in a sunlit Milan workshop surrounded by spruce wood shavings and hand planes, authentic skin texture, unpolished documentary realism",
    "Chroma / FLUX-Krea Modulated MMDiT · DPM++ 2M 14 steps", "chroma_flux_krea_bf16", "", 0.0f, 1024, 1280, 14, 3535, 1
  },
  {
    "seedvr2-4k-video-upscale", "SeedVR2 — 1-Step 4K Cinema Video Super-Res", "Video SR", "video",
    "1-step diffusion temporal super-resolution restoring razor-sharp 4K film grain, crisp foliage detail, and flicker-free motion coherence on archival 720p wildlife documentary footage",
    "SeedVR2 1-Step Video SR DiT · Causal3D Upsampler · 1 step", "seedvr2_video_sr_bf16", "", 0.0f, 3840, 2160, 1, 4096, 1
  },
  // --- Wave 5 Frontier Realtime Image, Video & Editing Models (10 -> 55 Total Curated Recipes!) ---
  {
    "sana-sprint-2step-realtime-1k", "Sana-Sprint 1.6B — 2-Step Realtime 1024px Photo", "Realtime Image", "image",
    "Crisp 35mm architectural photograph of a glass-and-basalt coastal observatory in Iceland at subarctic golden hour, clear ocean spray catching low amber sunlight, Leica SL3 28mm f/2, instant 2-step sCM realism",
    "Sana-Sprint 1.6B · Linear-DiT + Mix-FFN · 2 steps sCM", "sana_sprint_1600m_bf16", "", 0.0f, 1024, 1024, 2, 1602, 1
  },
  {
    "causvid-1.3b-4step-stream-rt", "CausVid-1.3B — 4-Step Realtime Streaming Video", "Realtime Video", "video",
    "Continuous interactive camera glide down a lantern-lit Kyoto alley in light rain, shimmering wet cobblestone reflections and softly swaying paper lanterns, zero drift across streaming 4-frame chunks",
    "CausVid-1.3B · 4-Step Block-Causal KV-Ring · W4A8+Sage2", "causvid_1.3b_rt_bf16", "", 0.0f, 832, 480, 4, 4041, 1
  },
  {
    "causvid-14b-w4a8-cinema-rt", "CausVid-14B W4A8 — 4-Step 1-GPU Streaming Cinema", "Realtime Video", "video",
    "Anamorphic 35mm continuous tracking shot through a sunlit Mediterranean pine forest opening onto turquoise sea cliffs, fluid handheld cinema motion, packed W4A8 resident on single 24GB GPU",
    "CausVid-14B · W4A8 INT4/INT8 + SageAttn-2 · 4 steps", "causvid_1.3b_rt_bf16", "", 0.0f, 1280, 720, 4, 1404, 1
  },
  {
    "framepack-i2v-60s-single-gpu", "FramePack I2V — 60-Second 1-GPU Long Video", "Long Video", "video",
    "Long-form 60-second anti-drifting I2V sequence of a vintage wooden sailboat tacking smoothly across a misty Nordic archipelago from sunrise through bright morning light, consistent hull and sail continuity",
    "FramePack Inverted Context Pyramid · 30fps · 1-GPU 60s", "framepack_i2v_60s_bf16", "", 0.0f, 832, 480, 12, 6001, 1
  },
  {
    "ltxv-098-distilled-4step-rt", "LTX-Video-0.9.8-Distilled — 4-Step Realtime T2V/I2V", "Realtime Video", "video",
    "Dynamic 24fps macro tracking shot of espresso crema swirling into cold milk inside a fluted glass tumbler under crisp morning window sidelight, razor-sharp fluid turbulence, 4-step distilled realtime video",
    "LTX-Video-0.9.8-Distilled · 4 steps · TaylorSeer + Sage2", "ltx_video_098_distilled_bf16", "", 0.0f, 1216, 704, 4, 9804, 1
  },
  {
    "skyreels-v2-infinite-df", "SkyReels-V2 — Infinite Diffusion-Forcing Film", "Long Video", "video",
    "Multi-shot continuous narrative tracking shot following a vintage bicycle courier weaving through autumn Prague tram streets at dusk, smooth diffusion-forcing temporal continuity across extended duration",
    "SkyReels-V2 Diffusion-Forcing · Causal3D + SpargeAttn", "skyreels_v2_df_bf16", "", 0.0f, 960, 544, 16, 2027, 1
  },
  {
    "step-video-t2v-high-motion", "Step-Video-T2V — 3D-RoPE High-Motion Action", "Video Action", "video",
    "High-speed 35mm cinema tracking shot of a rally car drifting across wet gravel switchbacks in Scottish mist, dramatic rooster-tail spray and crisp headlight beams slicing through twilight fog",
    "Step-Video-T2V · 3D-RoPE + TaylorSeer 2nd-Order · 12 steps", "step_video_t2v_30b_bf16", "", 0.0f, 1280, 720, 12, 3009, 1
  },
  {
    "wan22-ti2v-5b-realtime-compact", "Wan 2.2 TI2V-5B — Compact 5B Realtime T2V+I2V", "Realtime Video", "video",
    "Crisp 720p24 dolly push-in on a master watchmaker assembling a gold balance wheel under warm jeweler lamp light, micro-sharp reflections and steady hands, compact 5B dense T2V+I2V W4A8 realtime path",
    "Wan 2.2 TI2V-5B Compact · W4A8 + TaylorSeer + Causal3D", "wan2.2_ti2v_5b_bf16", "", 0.0f, 1280, 704, 12, 5022, 1
  },
  {
    "flux1-kontext-multiturn-edit", "FLUX.1-Kontext-Dev — Realtime Multi-Turn Edit", "Image Edit", "image",
    "Transform the daytime studio portrait seamlessly into moody rain-slicked twilight street lighting with neon reflections on glasses while locking subject identity, hair silhouette, and wardrobe weave verbatim",
    "FLUX.1-Kontext-Dev · W4A8 + TaylorSeer + UniPC 10 steps", "flux1_kontext_dev_bf16", "", 0.0f, 1024, 1024, 10, 1099, 1
  },
  {
    "qwen-image-edit-bilingual-rt", "Qwen-Image-Edit — Realtime Typography & Scene Edit", "Image Edit", "image",
    "Replace the storefront awning sign cleanly with crisp gold-leaf typography reading 'EUREKA ATELIER 2026' matching exact perspective, brick texture, ambient shadows, and natural 35mm lens depth",
    "Qwen-Image-Edit MSRoPE · W4A8 + SageAttn-2 · 10 steps", "qwen_image_bf16", "", 0.0f, 1024, 1024, 10, 2088, 1
  }
};

static void load_user_recipes(ec_recipe_lib_t *lib) {
  if (!lib->store_path[0]) return;
  FILE *fp = fopen(lib->store_path, "rb");
  if (!fp) return;
  fseek(fp, 0, SEEK_END);
  long sz = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  if (sz <= 0 || sz > 512 * 1024) { fclose(fp); return; }
  char *buf = (char *)malloc((size_t)sz + 1);
  if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return; }
  buf[sz] = '\0';
  fclose(fp);

  const char *p = buf;
  const char *buf_end = buf + sz;
  ec_json_skip_ws(&p, buf_end);
  if (p < buf_end && *p == '[') p++;
  while (p < buf_end && *p != ']' && lib->count < EC_MAX_RECIPES) {
    ec_json_skip_ws(&p, buf_end);
    if (p >= buf_end || *p == ']') break;
    if (*p == ',') { p++; continue; }
    const char *os = p;
    if (ec_json_skip_val(&p, buf_end, 0) != 0) break;
    if (*os != '{') continue;
    size_t olen = (size_t)(p - os);
    char *obj = (char *)malloc(olen + 1);
    if (!obj) break;
    memcpy(obj, os, olen);
    obj[olen] = '\0';

    ec_recipe_t r;
    memset(&r, 0, sizeof r);
    r.builtin = 0;
    ec_json_get_str(obj, "id",         r.id,         sizeof r.id,         "");
    ec_json_get_str(obj, "name",       r.name,       sizeof r.name,       "");
    ec_json_get_str(obj, "category",   r.category,   sizeof r.category,   "Custom");
    ec_json_get_str(obj, "modality",   r.modality,   sizeof r.modality,   "image");
    ec_json_get_str(obj, "prompt",     r.prompt,     sizeof r.prompt,     "");
    ec_json_get_str(obj, "camera",     r.camera,     sizeof r.camera,     "");
    ec_json_get_str(obj, "checkpoint", r.checkpoint, sizeof r.checkpoint, "");
    ec_json_get_str(obj, "lora",       r.lora,       sizeof r.lora,       "");
    r.lora_strength = (float)ec_json_get_num(obj, "lora_strength", 0.8);
    r.width         = (int)ec_json_get_num(obj, "width", 512);
    r.height        = (int)ec_json_get_num(obj, "height", 512);
    r.steps         = (int)ec_json_get_num(obj, "steps", 4);
    r.seed          = (uint32_t)ec_json_get_num(obj, "seed", 42);
    free(obj);
    if (r.id[0] && r.name[0]) lib->items[lib->count++] = r;
  }
  free(buf);
}

static void persist_user_recipes(const ec_recipe_lib_t *lib) {
  if (!lib->store_path[0]) return;
  FILE *fp = fopen(lib->store_path, "wb");
  if (!fp) return;
  fprintf(fp, "[\n");
  int first = 1;
  for (int i = 0; i < lib->count; i++) {
    const ec_recipe_t *r = &lib->items[i];
    if (r->builtin) continue;
    char ep[1536], en[192], ec[256], eck[256], el[256];
    json_esc(r->prompt, ep, sizeof ep);
    json_esc(r->name, en, sizeof en);
    json_esc(r->camera, ec, sizeof ec);
    json_esc(r->checkpoint, eck, sizeof eck);
    json_esc(r->lora, el, sizeof el);
    fprintf(fp, "%s  {\"id\":\"%s\",\"name\":\"%s\",\"category\":\"%s\",\"modality\":\"%s\","
                "\"prompt\":\"%s\",\"camera\":\"%s\",\"checkpoint\":\"%s\",\"lora\":\"%s\","
                "\"lora_strength\":%.2f,\"width\":%d,\"height\":%d,\"steps\":%d,\"seed\":%u}\n",
            first ? "" : ",", r->id, en, r->category, r->modality, ep, ec, eck, el,
            r->lora_strength, r->width, r->height, r->steps, r->seed);
    first = 0;
  }
  fprintf(fp, "]\n");
  fclose(fp);
}

void ec_recipes_init(ec_recipe_lib_t *lib, const char *user_store_json_path) {
  memset(lib, 0, sizeof *lib);
  if (user_store_json_path && user_store_json_path[0]) {
    snprintf(lib->store_path, sizeof lib->store_path, "%s", user_store_json_path);
  }
  size_t nb = sizeof BUILTIN_RECIPES / sizeof BUILTIN_RECIPES[0];
  for (size_t i = 0; i < nb && lib->count < EC_MAX_RECIPES; i++) {
    lib->items[lib->count++] = BUILTIN_RECIPES[i];
  }
  load_user_recipes(lib);
}

int ec_recipes_save_user(ec_recipe_lib_t *lib, const ec_recipe_t *r) {
  if (!lib || !r || !r->id[0] || !r->name[0]) return -1;
  for (int i = 0; i < lib->count; i++) {
    if (strcmp(lib->items[i].id, r->id) == 0) {
      if (lib->items[i].builtin) return -2;
      lib->items[i] = *r;
      lib->items[i].builtin = 0;
      persist_user_recipes(lib);
      return 0;
    }
  }
  if (lib->count >= EC_MAX_RECIPES) return -1;
  lib->items[lib->count] = *r;
  lib->items[lib->count].builtin = 0;
  lib->count++;
  persist_user_recipes(lib);
  return 0;
}

int ec_recipes_delete_user(ec_recipe_lib_t *lib, const char *id) {
  if (!lib || !id) return -1;
  for (int i = 0; i < lib->count; i++) {
    if (strcmp(lib->items[i].id, id) == 0 && !lib->items[i].builtin) {
      for (int j = i; j + 1 < lib->count; j++) lib->items[j] = lib->items[j + 1];
      lib->count--;
      persist_user_recipes(lib);
      return 0;
    }
  }
  return -1;
}

int ec_recipes_to_json(const ec_recipe_lib_t *lib, char *buf, size_t cap) {
  if (!lib || !buf || cap == 0) return 0;
  size_t pos = 0;
  int w = snprintf(buf, cap, "{\"count\":%d,\"recipes\":[", lib->count);
  if (w < 0) { buf[0] = '\0'; return 0; }
  if ((size_t)w >= cap) return (int)(cap - 1);
  pos = (size_t)w;
  for (int i = 0; i < lib->count && cap > pos + 1024; i++) {
    const ec_recipe_t *r = &lib->items[i];
    char ep[1536], en[192], ec[256], eck[256], el[256];
    json_esc(r->prompt, ep, sizeof ep);
    json_esc(r->name, en, sizeof en);
    json_esc(r->camera, ec, sizeof ec);
    json_esc(r->checkpoint, eck, sizeof eck);
    json_esc(r->lora, el, sizeof el);
    w = snprintf(buf + pos, cap - pos,
        "%s{\"id\":\"%s\",\"name\":\"%s\",\"category\":\"%s\",\"modality\":\"%s\","
        "\"prompt\":\"%s\",\"camera\":\"%s\",\"checkpoint\":\"%s\",\"lora\":\"%s\","
        "\"lora_strength\":%.2f,\"width\":%d,\"height\":%d,\"steps\":%d,\"seed\":%u,\"builtin\":%s}",
        i ? "," : "", r->id, en, r->category, r->modality, ep, ec, eck, el,
        r->lora_strength, r->width, r->height, r->steps, r->seed, r->builtin ? "true" : "false");
    if (w < 0) break;
    if ((size_t)w >= cap - pos) { pos = cap - 1; break; }
    pos += (size_t)w;
  }
  if (pos + 2 < cap) {
    memcpy(buf + pos, "]}", 3);
    pos += 2;
  } else {
    buf[pos < cap ? pos : cap - 1] = '\0';
  }
  return (int)pos;
}

int ec_prompt_library_to_json(char *buf, size_t cap) {
  return snprintf(buf, cap,
    "{"
    "\"cameras\":[\"Hasselblad X2D 100C\",\"Leica M11 Summilux\",\"ARRI Alexa 65 IMAX\",\"Phase One IQ4 150MP\",\"Sony A1 Mirrorless\",\"Fujifilm GFX 100 II\",\"Canon EOS R5\",\"Mamiya RZ67 Medium Format\",\"RED V-Raptor 8K VV\",\"Contax T2 35mm Point-and-Shoot\"],"
    "\"lenses\":[\"14mm ultra-wide rectilinear f/2.8\",\"24mm tilt-shift architectural f/8\",\"35mm anamorphic cinema f/1.4\",\"50mm Summilux f/1.4\",\"85mm editorial portrait f/1.4\",\"100mm macro focus-stack f/5.6\",\"135mm compressed bokeh f/1.8\",\"400mm wildlife telephoto f/2.8\",\"vintage Cooke Panchro 40mm\",\"Helios 44-2 swirly bokeh 58mm\"],"
    "\"lighting\":[\"natural window sidelight with dust motes\",\"golden hour rim backlight\",\"rain-slicked neon midnight reflections\",\"overhead studio strip softbox\",\"overcast diffused Nordic skylight\",\"chiaroscuro tungsten rim light\",\"practical warm candlelight\",\"volumetric god-rays through mist\",\"bioluminescent ambient glow\",\"high-key editorial cyclorama\"],"
    "\"film_stocks\":[\"Kodak Portra 400 color science\",\"Cinestill 800T tungsten halation\",\"Ilford HP5 Plus 400 monochrome grain\",\"Fujifilm Velvia 50 vivid landscape\",\"Kodak Ektachrome E100 slide transparency\",\"Kodak Vision3 500T cinema stock\",\"ARRI LogC4 naturalistic film grade\",\"Fuji Classic Chrome muted editorial\"],"
    "\"compositions\":[\"shallow depth of field creamy bokeh\",\"rule of thirds editorial framing\",\"rectilinear architectural verticals\",\"overhead flat-lay tabletop\",\"sweeping 2.39:1 anamorphic wide shot\",\"intimate macro focus stack\",\"low-angle monumental perspective\",\"symmetrical Kubrick one-point corridor\",\"over-the-shoulder candid documentary\"],"
    "\"color_grades\":[\"muted teal and burnt ochre cinema grade\",\"warm Kodak amber highlights & deep charcoal shadows\",\"crisp high-contrast monochrome silver gelatin\",\"pastel Nordic daylight minimal palette\",\"cyberpunk magenta & sodium-vapor night grade\",\"bleached bypass gritty film look\",\"velvet emerald & antique gold editorial\"],"
    "\"negative_prompts\":[\"blurry, low quality, distorted anatomy, watermark, text overlay, plastic skin\",\"static frozen frame, flicker, temporal jitter, morphing artifacts, overexposed\",\"extra limbs, deformed hands, bad proportions, oversaturated HDR, CGI sheen\",\"noisy audio, clipping distortion, muddiness, harsh sibilance, off-key pitch\"],"
    "\"video_camera_moves\":[\"slow 360 orbital dolly around subject\",\"smooth steady dolly-in push forward\",\"sweeping crane camera rise upward\",\"aerial FPV drone low-altitude glide\",\"handheld documentary tracking shot\",\"locked-off tripod cinemagraph frame\",\"subtle rack focus foreground to background\",\"panoramic whip-pan transition\",\"slow-motion 120fps tracking orbit\"],"
    "\"video_physics\":[\"crisp water droplets & wet surface specular ripples\",\"billowing silk fabric in golden hour wind\",\"delicate curling steam & volumetric smoke drift\",\"realistic ember sparks & drifting ash\",\"soft dappled leaf shadows swaying gently\",\"ocean surf foam breaking in slow motion\",\"warm breath vapor in crisp winter air\"],"
    "\"materials_3d\":[\"brushed titanium + anti-reflective sapphire glass PBR\",\"hand-thrown matte stoneware ceramic glaze\",\"weathered patinated bronze + oiled walnut\",\"translucent frosted acrylic + anodized aluminum\",\"forged carbon fiber weave + knurled steel\",\"sculpted travertine marble with natural veins\",\"hand-stitched saddle leather + solid brass\",\"iridescent dichroic optical glass\"],"
    "\"3d_styles\":[\"clean watertight studio turntable asset\",\"hard-surface industrial design prototype\",\"stylized hand-painted game hero prop\",\"architectural scale maquette model\",\"museum-grade sculptural porcelain artifact\",\"organic botanical macro specimen\",\"mid-century Scandinavian furniture render\"],"
    "\"music_genres\":[\"warm jazz house groove with Rhodes chords\",\"Kyoto rain lo-fi boom-bap beats\",\"Berlin warehouse melodic techno 132 BPM\",\"shimmering indie dream-pop vocal anthem\",\"sweeping Hans Zimmer orchestral trailer score\",\"Afrobeats Amapiano log drum summer groove\",\"Nordic ambient modular analog soundscape\",\"neo-soul funk pocket with live horns\",\"UK garage 2-step chopped vocal club\",\"acoustic folk fingerpicked intimate ballad\"],"
    "\"music_instruments\":[\"Fender Rhodes electric piano\",\"Moog Sub 37 analog bass\",\"Roland Juno-106 lush chorus pad\",\"acoustic brushed jazz kit\",\"upright double bass\",\"solo expressive cello + chamber strings\",\"vintage TR-909 punchy percussion\",\"chorus-drenched Fender Jazzmaster guitar\",\"deep Amapiano log drum\",\"felt grand piano with intimate hammer noise\"],"
    "\"music_structures\":[\"[Intro]\\n\",\"[Verse 1]\\n\",\"[Pre-Chorus]\\n\",\"[Chorus]\\n\",\"[Verse 2]\\n\",\"[Bridge]\\n\",\"[Drop]\\n\",\"[Instrumental Solo]\\n\",\"[Breakdown]\\n\",\"[Outro]\\n\"],"
    "\"music_palettes\":[\"warm analog Moog bass + brushed drums 124 BPM\",\"lush strings + solo cello cinematic 84 BPM\",\"lo-fi Rhodes chords + dusty vinyl breaks 92 BPM\",\"driving Berlin techno arpeggio + sub 132 BPM\"]"
    "}");
}

// ===========================================================================
// Pre-Seeded 20-Item Elite LoRA & QLoRA (NF4 / FP8 / DoRA / LoHa / LoKr) Catalog
// ===========================================================================
typedef struct {
  const char *id;
  const char *name;
  const char *arch;       // "flux2" | "wan22" | "acestep" | "trellis2"
  const char *format;     // "lora" | "qlora_nf4" | "qlora_fp8" | "dora" | "loha" | "lokr"
  int         rank;
  float       strength;
  const char *trigger;
  const char *repo;
  const char *filename;
  const char *desc;
} ec_lora_catalog_item_t;

static const ec_lora_catalog_item_t ELITE_LORA_CATALOG[] = {
  // --- Tongyi-MAI Z-Image-Turbo 6.15B Museum & Cinema LoRAs (4 curated local-ready adapters) ---
  {"zimage-arthouse-cinema", "Arthouse 35mm Cinema Still (bsArthouse)", "zimage", "lora", 32, 0.65f,
   "bsArthouse", "ostris/zimage_arthouse_cinema", "zimage-arthouse-cinema.safetensors",
   "A24 & Wong Kar-wai 35mm arthouse cinema framing, natural skin texture, practical tungsten light, subtle halation."},
  {"zimage-realism-cc12m", "Magnum Documentary Realism (Realism)", "zimage", "lora", 16, 0.65f,
   "Realism", "ostris/zimage_realism", "zimage-realism-cc12m.safetensors",
   "Strips plastic AI sheen completely — candid photojournalism grain, authentic natural light, unposed human texture."},
  {"zimage-technically-color", "1950s 3-Strip Technicolor (t3chnic4lly)", "zimage", "lora", 32, 0.55f,
   "t3chnic4lly", "ostris/zimage_technically_color", "zimage-technically-color.safetensors",
   "Lush dye-transfer 3-strip Technicolor palettes with rich emerald shadows and cinema tungsten density."},
  {"zimage-classic-painting", "Museum Old Master Oil (class1cpa1nt)", "zimage", "lora", 32, 0.58f,
   "class1cpa1nt", "ostris/zimage_classic_painting", "zimage-classic-painting.safetensors",
   "Baroque & Dutch Golden Age impasto brushwork, soft north-window chiaroscuro lighting, linen canvas texture."},
  // --- FLUX.2-klein-4B Photoreal Image LoRAs ---
  {"flux2-consistence-edit-4b", "Identity & Subject Consistency (r128)", "flux2", "lora", 128, 0.85f,
   "consistent subject, natural lighting", "xocialize/consistence-edit-FLUX.2-klein-4B-lora", "flux2-consistence-edit-4b.safetensors",
   "High-rank BF16 adapter locking character identity, wardrobe, and studio lighting continuity across multi-shot edits."},
  {"flux2-refcontrol-depth", "Depth & Architectural Structure Control", "flux2", "lora", 32, 0.85f,
   "crisp depth perspective, rectilinear lines", "thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora", "flux2-refcontrol-depth.safetensors",
   "Precision spatial depth conditioning adapter for razor-sharp architectural geometry, interior staging, and product perspective."},
  // --- Wan 2.2 TI2V-5B Cinema Video LoRAs ---
  {"wan22-hstoric-color-5b", "HSToric 1970s 35mm Cinema Film", "wan22", "lora", 32, 0.85f,
   "HST style HD film", "Aitrepreneur/Wan2.2-TI2V-5B-HSToric-Color", "wan22-hstoric-color-5b.safetensors",
   "Authentic 1970s Kodak film color science, organic silver grain, and natural motion cadence on Wan 2.2 TI2V-5B."},
  {"wan22-cinemagraph-5b", "Locked-Tripod Living Cinemagraph", "wan22", "lora", 16, 0.85f,
   "locked tripod, subtle atmospheric motion", "hmb/wan22-ti2v-5b-cinemagraph-lora", "wan22-cinemagraph-5b.safetensors",
   "Locks architectural & portrait framing on a rock-steady tripod while animating water, steam, foliage, and light."},
  {"wan22-turbo-r64-fp16", "Wan 2.2 TI2V-5B 6-Step Turbo (FP16 r64)", "wan22", "lora", 64, 1.00f,
   "", "hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF", "wan22-turbo-r64-fp16.safetensors",
   "Step-distillation rank-64 FP16 adapter enabling rapid 6-step draft video previews."},
  // --- ACE-Step 1.5 Music & Audio Adapters ---
  {"acestep-ambient-dream", "Ambient Dreamscape & Film Texture", "acestep", "lora", 64, 0.80f,
   "ambient dreamscape, lush analog pads, wide reverb", "DisturbingTheField/ACE-Step-v1.5-ambient_dream1-LoRA", "acestep-ambient-dream.safetensors",
   "Expansive stereo soundstage tuned for atmospheric cinema scores, modular synth pads, and meditative textures."},
  {"acestep-afro-amapiano-nf4", "Naija Afrobeats & Amapiano Percussion", "acestep", "lora", 128, 0.85f,
   "afrobeats groove, talking drum, amapiano log drum", "David-A-Amoo/ACE-Step-1.5-Naija-Legacy-Rhythms-LoRA-v1", "acestep-afro-amapiano-nf4.safetensors",
   "Authentic West African percussion, syncopated log-drum basslines, warm shakers, and modern Lagos studio pocket."},
  // --- TRELLIS.2 1.3B 3D Asset LoRAs ---
  {"trellis2-hardsurface-cad-lora", "Automotive & Hard-Surface CAD Sculpt", "trellis2", "lora", 16, 0.85f,
   "clean automotive surfacing, crisp panel bevels", "PoochieMama/trellis2-cars-lora-v2", "trellis2-hardsurface-cad-lora.safetensors",
   "Sharpens hard-surface body lines, wheel arches, and symmetric industrial silhouettes in TRELLIS.2 sparse-structure flow."}
};

int ec_lora_catalog_to_json(const ec_storage_vault_t *vault, char *buf, size_t cap) {
  if (!buf || cap == 0) return 0;
  size_t n_items = sizeof(ELITE_LORA_CATALOG) / sizeof(ELITE_LORA_CATALOG[0]);
  size_t pos = 0;
  int w = snprintf(buf, cap, "{\"count\":%zu,\"catalog\":[", n_items);
  if (w < 0) { buf[0] = '\0'; return 0; }
  if ((size_t)w >= cap) return (int)(cap - 1);
  pos = (size_t)w;
  for (size_t i = 0; i < n_items && cap > pos + 640; i++) {
    const ec_lora_catalog_item_t *c = &ELITE_LORA_CATALOG[i];
    const ec_storage_asset_t *found = vault ? ec_storage_find(vault, EC_ASSET_LORA, c->id) : NULL;
    if (!found && vault && !strchr(c->filename, '/') &&
        strcmp(c->filename, "adapter_model.safetensors") != 0 &&
        strcmp(c->filename, "pytorch_lora_weights.safetensors") != 0) {
      found = ec_storage_find(vault, EC_ASSET_LORA, c->filename);
    }
    char ed[512], et[256], ep[512];
    json_esc(c->desc, ed, sizeof ed);
    json_esc(c->trigger, et, sizeof et);
    json_esc(found ? found->path : "", ep, sizeof ep);
    w = snprintf(buf + pos, cap - pos,
        "%s{\"id\":\"%s\",\"name\":\"%s\",\"arch\":\"%s\",\"format\":\"%s\","
        "\"rank\":%d,\"strength\":%.2f,\"trigger\":\"%s\",\"repo\":\"%s\","
        "\"filename\":\"%s\",\"desc\":\"%s\",\"installed\":%s,\"local_path\":\"%s\"}",
        i ? "," : "", c->id, c->name, c->arch, c->format, c->rank, c->strength,
        et, c->repo, c->filename, ed, found ? "true" : "false", ep);
    if (w < 0) break;
    if ((size_t)w >= cap - pos) { pos = cap - 1; break; }
    pos += (size_t)w;
  }
  if (pos + 2 < cap) {
    memcpy(buf + pos, "]}", 3);
    pos += 2;
  } else {
    buf[pos < cap ? pos : cap - 1] = '\0';
  }
  return (int)pos;
}

// ===========================================================================
// Pure-C11 PNG Embedded ComfyUI Metadata Extractor (tEXt / iTXt, zero libpng!)
// ===========================================================================
static uint32_t rd_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

int ec_png_extract_comfy_json(const uint8_t *png, size_t len, char *out_json, size_t out_cap) {
  static const uint8_t SIG[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
  if (!png || len < 33 || memcmp(png, SIG, 8) != 0 || !out_json || out_cap < 32) return -1;

  size_t off = 8;
  size_t best_len = 0;
  int found_prompt = 0;

  while (off + 12 <= len) {
    uint32_t clen = rd_be32(png + off);
    const char *ctype = (const char *)(png + off + 4);
    if (off + 12 + clen > len) break;
    const uint8_t *data = png + off + 8;

    if (memcmp(ctype, "tEXt", 4) == 0 && clen > 7) {
      const uint8_t *nul = (const uint8_t *)memchr(data, 0, clen);
      if (nul) {
        size_t klen = (size_t)(nul - data);
        int is_prompt = (klen == 6 && memcmp(data, "prompt", 6) == 0);
        int is_wf     = (klen == 8 && memcmp(data, "workflow", 8) == 0);
        if (is_prompt || (is_wf && !found_prompt)) {
          size_t vlen = clen - klen - 1;
          if (vlen > 2 && vlen < out_cap) {
            memcpy(out_json, nul + 1, vlen);
            out_json[vlen] = '\0';
            best_len = vlen;
            if (is_prompt) found_prompt = 1;
          }
        }
      }
    } else if (memcmp(ctype, "iTXt", 4) == 0 && clen > 10) {
      const uint8_t *nul = (const uint8_t *)memchr(data, 0, clen);
      if (nul && (size_t)(nul - data) + 5 < clen) {
        size_t klen = (size_t)(nul - data);
        uint8_t comp_flag = nul[1];
        if (comp_flag == 0) {
          int is_prompt = (klen == 6 && memcmp(data, "prompt", 6) == 0);
          int is_wf     = (klen == 8 && memcmp(data, "workflow", 8) == 0);
          if (is_prompt || (is_wf && !found_prompt)) {
            // Skip compression_flag(1), compression_method(1), language\0, translated\0
            const uint8_t *q = nul + 3;
            const uint8_t *end = data + clen;
            while (q < end && *q != 0) q++;
            if (q < end) q++;
            while (q < end && *q != 0) q++;
            if (q < end) q++;
            size_t vlen = (size_t)(end - q);
            if (vlen > 2 && vlen < out_cap) {
              memcpy(out_json, q, vlen);
              out_json[vlen] = '\0';
              best_len = vlen;
              if (is_prompt) found_prompt = 1;
            }
          }
        }
      }
    }
    off += 12 + (size_t)clen;
  }
  return (int)best_len;
}

// ===========================================================================
// Universal ComfyUI JSON Normalizer (API format OR LiteGraph UI format!)
// Powered by shared creative/ec_json.h RFC-8259 cursor helpers.
// ===========================================================================
static inline void skip_json_ws(const char **pp) { ec_json_skip_ws(pp, NULL); }
static inline int  grab_json_string(const char **pp, char *dst, size_t cap) { return ec_json_read_str(pp, NULL, dst, cap); }
static inline void skip_json_val(const char **pp) { (void)ec_json_skip_val(pp, NULL, 0); }

static int ci_has(const char *h, const char *n) {
  if (!h || !n) return 0;
  size_t nl = strlen(n);
  for (const char *p = h; *p; p++) if (strncasecmp(p, n, nl) == 0) return 1;
  return 0;
}

static inline const char *find_obj_key(const char *obj_s, const char *obj_e, const char *target_key) {
  return ec_json_find_key(obj_s, obj_e, target_key, NULL);
}

typedef struct {
  int    id;
  char   type[128];
  char   wstrs[6][1024];
  int    n_wstrs;
  double wnums[12];
  int    n_wnums;
  char   in_names[16][48];
  int    in_link_ids[16];
  int    n_ins;
  // Optional Power Lora Loader (rgthree) inline specs
  char   rg_loras[4][192];
  float  rg_strengths[4];
  int    n_rg_loras;
} lg_node_t;

typedef struct {
  int id;
  int from_node;
  int from_slot;
  int to_node;
  int to_slot;
} lg_link_t;

typedef struct {
  char       uuid[64];
  char       in_names[16][48];
  int        n_sg_in;
  lg_node_t *nodes;
  int        n_nodes;
  lg_link_t *links;
  int        n_links;
} lg_subgraph_t;

#define LG_MAX_NODES 512
#define LG_MAX_LINKS 2048
#define LG_MAX_SG    16

static int parse_lg_links(const char *arr_s, const char *arr_e, lg_link_t *out, int cap) {
  int cnt = 0;
  if (!arr_s || *arr_s != '[') return 0;
  const char *p = arr_s + 1;
  while (p < arr_e && *p != ']' && cnt < cap) {
    skip_json_ws(&p);
    if (*p == ',') { p++; continue; }
    if (*p == '[') {
      // Classic LiteGraph tuple: [id, origin_id, origin_slot, target_id, target_slot, type]
      p++;
      lg_link_t L = {0, -1, 0, -1, 0};
      L.id = (int)strtol(p, (char **)&p, 10);
      if (*p == ',') p++;
      L.from_node = (int)strtol(p, (char **)&p, 10);
      if (*p == ',') p++;
      L.from_slot = (int)strtol(p, (char **)&p, 10);
      if (*p == ',') p++;
      L.to_node = (int)strtol(p, (char **)&p, 10);
      if (*p == ',') p++;
      L.to_slot = (int)strtol(p, (char **)&p, 10);
      out[cnt++] = L;
      while (p < arr_e && *p != ']') p++;
      if (p < arr_e && *p == ']') p++;
    } else if (*p == '{') {
      // ComfyUI 2026 Subgraph link object: {"id":137,"origin_id":68,"origin_slot":0,"target_id":62,"target_slot":0}
      const char *os = p;
      skip_json_val(&p);
      const char *oe = p;
      lg_link_t L = {0, -1, 0, -1, 0};
      const char *v;
      if ((v = find_obj_key(os, oe, "id")))          L.id = (int)strtol(v, NULL, 10);
      if ((v = find_obj_key(os, oe, "origin_id")))   L.from_node = (int)strtol(v, NULL, 10);
      if ((v = find_obj_key(os, oe, "origin_slot"))) L.from_slot = (int)strtol(v, NULL, 10);
      if ((v = find_obj_key(os, oe, "target_id")))   L.to_node = (int)strtol(v, NULL, 10);
      if ((v = find_obj_key(os, oe, "target_slot"))) L.to_slot = (int)strtol(v, NULL, 10);
      out[cnt++] = L;
    } else {
      break;
    }
  }
  return cnt;
}

static int parse_lg_nodes(const char *arr_s, const char *arr_e, lg_node_t *out, int cap) {
  int cnt = 0;
  if (!arr_s || *arr_s != '[') return 0;
  const char *p = arr_s + 1;
  while (p < arr_e && *p != ']' && cnt < cap) {
    skip_json_ws(&p);
    if (*p == ',') { p++; continue; }
    if (*p != '{') break;
    const char *os = p;
    skip_json_val(&p);
    const char *oe = p;

    lg_node_t *nd = &out[cnt];
    memset(nd, 0, sizeof *nd);
    nd->id = -1;

    const char *q = os + 1;
    while (q < oe) {
      skip_json_ws(&q);
      if (q >= oe || *q == '}') break;
      if (*q == ',') { q++; continue; }
      char fk[64] = {0};
      if (grab_json_string(&q, fk, sizeof fk) != 0) break;
      skip_json_ws(&q);
      if (*q == ':') q++;
      skip_json_ws(&q);

      if (strcmp(fk, "id") == 0) {
        nd->id = (int)strtol(q, (char **)&q, 10);
      } else if (strcmp(fk, "type") == 0) {
        grab_json_string(&q, nd->type, sizeof nd->type);
      } else if (strcmp(fk, "widgets_values") == 0 && *q == '[') {
        q++;
        while (q < oe && *q != ']') {
          skip_json_ws(&q);
          if (*q == ',') { q++; continue; }
          if (*q == '"') {
            char tmp[1024] = {0};
            grab_json_string(&q, tmp, sizeof tmp);
            if (nd->n_wstrs < 6) {
              snprintf(nd->wstrs[nd->n_wstrs], sizeof nd->wstrs[0], "%s", tmp);
              nd->n_wstrs++;
            }
          } else if (*q == '-' || isdigit((unsigned char)*q)) {
            double dv = strtod(q, (char **)&q);
            if (nd->n_wnums < 12) nd->wnums[nd->n_wnums++] = dv;
          } else if (*q == '{') {
            // Support Power Lora Loader (rgthree): {"on":true,"lora":"foo.safetensors","strength":0.8}
            const char *ws = q;
            skip_json_val(&q);
            const char *we = q;
            const char *on_v = find_obj_key(ws, we, "on");
            const char *lo_v = find_obj_key(ws, we, "lora");
            const char *st_v = find_obj_key(ws, we, "strength");
            int is_on = (!on_v || strncmp(on_v, "true", 4) == 0);
            if (is_on && lo_v && *lo_v == '"' && nd->n_rg_loras < 4) {
              const char *lv = lo_v;
              char lname[192] = {0};
              if (grab_json_string(&lv, lname, sizeof lname) == 0 && lname[0] && strcasecmp(lname, "None") != 0) {
                snprintf(nd->rg_loras[nd->n_rg_loras], sizeof nd->rg_loras[0], "%s", lname);
                nd->rg_strengths[nd->n_rg_loras] = st_v ? strtof(st_v, NULL) : 0.85f;
                nd->n_rg_loras++;
              }
            }
          } else {
            skip_json_val(&q);
          }
        }
        if (q < oe && *q == ']') q++;
      } else if (strcmp(fk, "inputs") == 0 && *q == '[') {
        q++;
        while (q < oe && *q != ']') {
          skip_json_ws(&q);
          if (*q == ',') { q++; continue; }
          if (*q == '{') {
            const char *is = q;
            skip_json_val(&q);
            const char *ie = q;
            const char *nv = find_obj_key(is, ie, "name");
            const char *lv = find_obj_key(is, ie, "link");
            if (nv && *nv == '"' && lv && nd->n_ins < 16) {
              char iname[48] = {0};
              const char *nv2 = nv;
              grab_json_string(&nv2, iname, sizeof iname);
              if (*lv == '-' || isdigit((unsigned char)*lv)) {
                snprintf(nd->in_names[nd->n_ins], sizeof nd->in_names[0], "%s", iname);
                nd->in_link_ids[nd->n_ins] = (int)strtol(lv, NULL, 10);
                nd->n_ins++;
              }
            }
          } else {
            skip_json_val(&q);
          }
        }
        if (q < oe && *q == ']') q++;
      } else {
        skip_json_val(&q);
      }
    }
    if (nd->id >= 0 && nd->type[0]) cnt++;
  }
  return cnt;
}

static const lg_node_t *find_lg_node(const lg_node_t *nodes, int n_nodes, int id) {
  for (int i = 0; i < n_nodes; i++) if (nodes[i].id == id) return &nodes[i];
  return NULL;
}

static const lg_link_t *find_lg_link(const lg_link_t *links, int n_links, int lid) {
  for (int i = 0; i < n_links; i++) if (links[i].id == lid) return &links[i];
  return NULL;
}

// Trace backward from any conditioning/string node to recover exact positive vs negative prompt!
static int trace_lg_prompt(
    const lg_node_t *nodes, int n_nodes, const lg_link_t *links, int n_links,
    int node_id, int from_slot, char *out, size_t cap, int depth) {
  if (depth > 8 || !out || cap < 2) return 0;
  const lg_node_t *nd = find_lg_node(nodes, n_nodes, node_id);
  if (!nd) return 0;
  const char *t = nd->type;

  // Explicit empty negative conditioning -> do NOT overwrite with heuristics!
  if (ci_has(t, "ConditioningZeroOut")) {
    out[0] = '\0';
    return 1;
  }

  // Qwen-Image 2.1 dual-output text encoder: slot 0 = positive (wstrs[0]), slot 1 = negative (wstrs[1])
  if (ci_has(t, "TextEncodeQwenImage")) {
    int idx = (from_slot == 1 && nd->n_wstrs > 1) ? 1 : 0;
    if (nd->n_wstrs > idx && nd->wstrs[idx][0]) {
      snprintf(out, cap, "%.*s", (int)(cap - 1), nd->wstrs[idx]);
      return 1;
    }
  }

  // ACE-Step 1.5 audio text encoder: wstrs[0] = tags/caption
  if (ci_has(t, "TextEncodeAceStepAudio")) {
    if (nd->n_wstrs > 0 && nd->wstrs[0][0]) {
      snprintf(out, cap, "%.*s", (int)(cap - 1), nd->wstrs[0]);
      return 1;
    }
  }

  // Standard CLIPTextEncode / CLIPTextEncodeFlux / PrimitiveString* / ShowText
  if (ci_has(t, "CLIPTextEncode") || ci_has(t, "PrimitiveString") ||
      ci_has(t, "StringLiteral") || ci_has(t, "PromptText") || ci_has(t, "ShowText")) {
    // First follow linked "text" / "string" / "clip_l" / "t5xxl" input if wired!
    for (int i = 0; i < nd->n_ins; i++) {
      if (ci_has(nd->in_names[i], "text") || ci_has(nd->in_names[i], "string") ||
          ci_has(nd->in_names[i], "prompt") || ci_has(nd->in_names[i], "t5")) {
        const lg_link_t *lk = find_lg_link(links, n_links, nd->in_link_ids[i]);
        if (lk && trace_lg_prompt(nodes, n_nodes, links, n_links, lk->from_node, lk->from_slot, out, cap, depth + 1)) {
          if (out[0]) return 1;
        }
      }
    }
    if (nd->n_wstrs > 0 && nd->wstrs[0][0]) {
      snprintf(out, cap, "%.*s", (int)(cap - 1), nd->wstrs[0]);
      return 1;
    }
  }

  // PrimitiveNode holding a string
  if (strcmp(t, "PrimitiveNode") == 0 && nd->n_wstrs > 0 && nd->wstrs[0][0]) {
    snprintf(out, cap, "%.*s", (int)(cap - 1), nd->wstrs[0]);
    return 1;
  }

  // KJNodes GetNode -> find matching SetNode with same channel name wstrs[0]
  if (strcmp(t, "GetNode") == 0 && nd->n_wstrs > 0) {
    for (int i = 0; i < n_nodes; i++) {
      if (strcmp(nodes[i].type, "SetNode") == 0 && nodes[i].n_wstrs > 0 &&
          strcmp(nodes[i].wstrs[0], nd->wstrs[0]) == 0 && nodes[i].n_ins > 0) {
        const lg_link_t *lk = find_lg_link(links, n_links, nodes[i].in_link_ids[0]);
        if (lk) return trace_lg_prompt(nodes, n_nodes, links, n_links, lk->from_node, lk->from_slot, out, cap, depth + 1);
      }
    }
  }

  // Passthrough conditioning modifiers (FluxGuidance, ConditioningCombine, ConditioningSetArea, etc.)
  if (ci_has(t, "Conditioning") || ci_has(t, "Guidance") || ci_has(t, "ControlNetApply") || ci_has(t, "Reroute")) {
    for (int i = 0; i < nd->n_ins; i++) {
      const lg_link_t *lk = find_lg_link(links, n_links, nd->in_link_ids[i]);
      if (lk && trace_lg_prompt(nodes, n_nodes, links, n_links, lk->from_node, lk->from_slot, out, cap, depth + 1)) {
        return 1;
      }
    }
  }
  return 0;
}

static void detect_modality_from_type(const char *ct, int *has_music, int *has_3d, int *has_video) {
  if (!ct || !ct[0]) return;
  if (ci_has(ct, "AceStep") || ci_has(ct, "VAEDecodeAudio") || ci_has(ct, "SaveAudio") || ci_has(ct, "LatentAudio"))
    *has_music = 1;
  if (ci_has(ct, "Trellis") || ci_has(ct, "Pixal3D") || ci_has(ct, "Save3D") || ci_has(ct, "MeshToFile3D") || ci_has(ct, "Preview3D"))
    *has_3d = 1;
  if (ci_has(ct, "Wan22") || ci_has(ct, "WanVideo") || ci_has(ct, "CreateVideo") || ci_has(ct, "SaveVideo") ||
      ci_has(ct, "VHS_VideoCombine") || ci_has(ct, "LatentVideo") || ci_has(ct, "LTXV"))
    *has_video = 1;
}

static int is_better_checkpoint(const char *cand, const char *cur, const ec_storage_vault_t *vault) {
  if (!cand || !cand[0]) return 0;
  if (!cur || !cur[0]) return 1;
  // Prefer distilled 4-step flux-2-klein-4b over flux-2-klein-base-4b when both appear in multi-subgraph templates
  if (ci_has(cur, "base") && !ci_has(cand, "base")) return 1;
  if (vault) {
    const ec_storage_asset_t *ac = ec_storage_find(vault, EC_ASSET_CHECKPOINT, cand);
    const ec_storage_asset_t *ao = ec_storage_find(vault, EC_ASSET_CHECKPOINT, cur);
    if (ac && !ao) return 1;
  }
  return 0;
}

int ec_comfy_normalize_and_resolve(
    const char *raw_json,
    const ec_storage_vault_t *vault,
    char *out_api_json, size_t out_api_cap,
    ec_comfy_import_info_t *info) {
  memset(info, 0, sizeof *info);
  snprintf(info->modality, sizeof info->modality, "image");
  info->width = 512; info->height = 512; info->steps = 4; info->seed = 42;
  if (!raw_json || !out_api_json || out_api_cap < 64) {
    snprintf(info->error, sizeof info->error, "empty workflow json");
    return -1;
  }

  const char *root_s = raw_json;
  skip_json_ws(&root_s);
  const char *root_e = raw_json + strlen(raw_json);
  const char *top_nodes = (*root_s == '{') ? find_obj_key(root_s, root_e, "nodes") : NULL;
  const char *top_links = (*root_s == '{') ? find_obj_key(root_s, root_e, "links") : NULL;
  int is_litegraph = (top_nodes != NULL && *top_nodes == '[' && top_links != NULL && *top_links == '[');

  snprintf(info->source_format, sizeof info->source_format, "%s",
           is_litegraph ? "comfy_litegraph_ui" : "comfy_api");

  int has_music = 0, has_3d = 0, has_video = 0;

  if (!is_litegraph) {
    // API format: extract all nodes, modality, pos/neg link targets, 2026 node classes
    snprintf(out_api_json, out_api_cap, "%s", raw_json);
    typedef struct { char id[32]; char ct[128]; char text[768]; char text2[768]; char pos_ref[32]; int pos_slot; char neg_ref[32]; int neg_slot; } api_nd_t;
    api_nd_t *ands = (api_nd_t *)calloc(256, sizeof(api_nd_t));
    int n_ands = 0;

    if (*root_s == '{') {
      const char *p = root_s + 1;
      while (p < root_e && n_ands < 256) {
        skip_json_ws(&p);
        if (p >= root_e || *p == '}') break;
        if (*p == ',') { p++; continue; }
        char nid[32] = {0};
        if (grab_json_string(&p, nid, sizeof nid) != 0) break;
        skip_json_ws(&p);
        if (*p == ':') p++;
        skip_json_ws(&p);
        if (*p != '{') { skip_json_val(&p); continue; }
        const char *os = p;
        skip_json_val(&p);
        const char *oe = p;

        const char *ct_v = find_obj_key(os, oe, "class_type");
        if (!ct_v || *ct_v != '"') continue;
        api_nd_t *an = &ands[n_ands];
        snprintf(an->id, sizeof an->id, "%s", nid);
        const char *ct_p = ct_v;
        grab_json_string(&ct_p, an->ct, sizeof an->ct);
        n_ands++;
        info->node_count++;

        detect_modality_from_type(an->ct, &has_music, &has_3d, &has_video);
        const char *ins = find_obj_key(os, oe, "inputs");
        if (!ins || *ins != '{') continue;
        const char *ins_end = ins;
        skip_json_val(&ins_end);

        const char *v;
        if (ci_has(an->ct, "LoadImage")) {
          info->needs_image_input = 1;
          if ((v = find_obj_key(ins, ins_end, "image")) && *v == '"') {
            const char *vp = v; grab_json_string(&vp, info->input_image_hint, sizeof info->input_image_hint);
          }
        }
        if (ci_has(an->ct, "TextEncodeAceStepAudio")) {
          if ((v = find_obj_key(ins, ins_end, "tags")) && *v == '"') {
            const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text);
            snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", an->text);
          }
          if ((v = find_obj_key(ins, ins_end, "lyrics")) && *v == '"') {
            const char *vp = v; grab_json_string(&vp, info->extracted_lyrics, sizeof info->extracted_lyrics);
          }
          if ((v = find_obj_key(ins, ins_end, "bpm")))      info->bpm = (int)strtol(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "duration"))) info->duration_sec = strtof(v, NULL);
        } else if (ci_has(an->ct, "TextEncodeQwenImage")) {
          if ((v = find_obj_key(ins, ins_end, "prompt")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text); }
          else if ((v = find_obj_key(ins, ins_end, "text")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text); }
          if ((v = find_obj_key(ins, ins_end, "negative_prompt")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text2, sizeof an->text2); }
        } else if (ci_has(an->ct, "CLIPTextEncode") || ci_has(an->ct, "PrimitiveString") || ci_has(an->ct, "Prompt")) {
          if ((v = find_obj_key(ins, ins_end, "text")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text); }
          else if ((v = find_obj_key(ins, ins_end, "value")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text); }
          else if ((v = find_obj_key(ins, ins_end, "t5xxl")) && *v == '"') { const char *vp = v; grab_json_string(&vp, an->text, sizeof an->text); }
        }
        if (ci_has(an->ct, "CheckpointLoader") || ci_has(an->ct, "UNETLoader") || ci_has(an->ct, "DiffusionModel")) {
          v = find_obj_key(ins, ins_end, "ckpt_name");
          if (!v) v = find_obj_key(ins, ins_end, "unet_name");
          if (v && *v == '"') {
            char ck[192] = {0}; const char *vp = v; grab_json_string(&vp, ck, sizeof ck);
            if (is_better_checkpoint(ck, info->extracted_checkpoint, vault))
              snprintf(info->extracted_checkpoint, sizeof info->extracted_checkpoint, "%s", ck);
          }
        }
        if (ci_has(an->ct, "LoraLoader") && info->n_loras < 4) {
          if ((v = find_obj_key(ins, ins_end, "lora_name")) && *v == '"') {
            const char *vp = v;
            if (grab_json_string(&vp, info->extracted_loras[info->n_loras], sizeof info->extracted_loras[0]) == 0 &&
                info->extracted_loras[info->n_loras][0]) {
              const char *sv = find_obj_key(ins, ins_end, "strength_model");
              info->extracted_lora_strengths[info->n_loras] = sv ? strtof(sv, NULL) : 0.85f;
              info->n_loras++;
            }
          }
        }
        if (ci_has(an->ct, "EmptyAceStep") && ci_has(an->ct, "Audio")) {
          if ((v = find_obj_key(ins, ins_end, "seconds"))) info->duration_sec = strtof(v, NULL);
        } else if (ci_has(an->ct, "LatentVideo") || ci_has(an->ct, "ImageToVideoLatent")) {
          if ((v = find_obj_key(ins, ins_end, "width")))  info->width  = (int)strtol(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "height"))) info->height = (int)strtol(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "length"))) info->frames = (int)strtol(v, NULL, 10);
        } else if (ci_has(an->ct, "Empty") && ci_has(an->ct, "Latent")) {
          if ((v = find_obj_key(ins, ins_end, "width")))  info->width  = (int)strtol(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "height"))) info->height = (int)strtol(v, NULL, 10);
        }
        if (ci_has(an->ct, "Sampler") || ci_has(an->ct, "Scheduler") || ci_has(an->ct, "Guider") || ci_has(an->ct, "RandomNoise")) {
          if ((v = find_obj_key(ins, ins_end, "steps")))      info->steps = (int)strtol(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "seed")))       info->seed  = (uint32_t)strtoull(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "noise_seed"))) info->seed  = (uint32_t)strtoull(v, NULL, 10);
          if ((v = find_obj_key(ins, ins_end, "positive")) && *v == '[') {
            const char *vp = v + 1; grab_json_string(&vp, an->pos_ref, sizeof an->pos_ref);
            skip_json_ws(&vp); if (*vp == ',') { vp++; an->pos_slot = (int)strtol(vp, NULL, 10); }
          }
          if ((v = find_obj_key(ins, ins_end, "negative")) && *v == '[') {
            const char *vp = v + 1; grab_json_string(&vp, an->neg_ref, sizeof an->neg_ref);
            skip_json_ws(&vp); if (*vp == ',') { vp++; an->neg_slot = (int)strtol(vp, NULL, 10); }
          }
        }
      }
    }

    // Resolve positive & negative prompts via API sampler links first!
    for (int i = 0; i < n_ands; i++) {
      if (ands[i].pos_ref[0]) {
        for (int j = 0; j < n_ands; j++) {
          if (strcmp(ands[j].id, ands[i].pos_ref) == 0 && ands[j].text[0]) {
            snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", ands[j].text);
            break;
          }
        }
      }
      if (ands[i].neg_ref[0]) {
        for (int j = 0; j < n_ands; j++) {
          if (strcmp(ands[j].id, ands[i].neg_ref) == 0) {
            const char *nt = (ands[i].neg_slot == 1 && ands[j].text2[0]) ? ands[j].text2 : ands[j].text;
            if (nt[0]) snprintf(info->extracted_neg_prompt, sizeof info->extracted_neg_prompt, "%s", nt);
            break;
          }
        }
      }
    }
    // Fallback if API workflow didn't link sampler directly
    if (!info->extracted_prompt[0]) {
      for (int i = 0; i < n_ands; i++) {
        if (ands[i].text[0] && strlen(ands[i].text) > strlen(info->extracted_prompt)) {
          snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", ands[i].text);
        }
      }
    }
    free(ands);
  } else {
    // LiteGraph UI JSON v2: Parse top-level graph + ComfyUI 2026 definitions.subgraphs[] and flatten!
    lg_node_t *nodes = (lg_node_t *)calloc(LG_MAX_NODES, sizeof(lg_node_t));
    lg_link_t *links = (lg_link_t *)calloc(LG_MAX_LINKS, sizeof(lg_link_t));
    lg_subgraph_t *sgs = (lg_subgraph_t *)calloc(LG_MAX_SG, sizeof(lg_subgraph_t));
    int n_nodes = 0, n_links = 0, n_sgs = 0;

    if (nodes && links && sgs) {
      const char *top_nodes_e = top_nodes; skip_json_val(&top_nodes_e);
      const char *top_links_e = top_links; skip_json_val(&top_links_e);
      n_nodes = parse_lg_nodes(top_nodes, top_nodes_e, nodes, LG_MAX_NODES);
      n_links = parse_lg_links(top_links, top_links_e, links, LG_MAX_LINKS);

      // Parse ComfyUI 2026 definitions.subgraphs[] if present
      const char *defs = find_obj_key(root_s, root_e, "definitions");
      if (defs && *defs == '{') {
        const char *defs_e = defs; skip_json_val(&defs_e);
        const char *sg_arr = find_obj_key(defs, defs_e, "subgraphs");
        if (sg_arr && *sg_arr == '[') {
          const char *sg_arr_e = sg_arr; skip_json_val(&sg_arr_e);
          const char *sp = sg_arr + 1;
          while (sp < sg_arr_e && *sp != ']' && n_sgs < LG_MAX_SG) {
            skip_json_ws(&sp);
            if (*sp == ',') { sp++; continue; }
            if (*sp != '{') break;
            const char *ss = sp; skip_json_val(&sp); const char *se = sp;
            lg_subgraph_t *sg = &sgs[n_sgs];
            const char *idv = find_obj_key(ss, se, "id");
            if (idv && *idv == '"') { const char *iv = idv; grab_json_string(&iv, sg->uuid, sizeof sg->uuid); }
            const char *sins = find_obj_key(ss, se, "inputs");
            if (sins && *sins == '[') {
              const char *sins_e = sins; skip_json_val(&sins_e);
              const char *ip = sins + 1;
              while (ip < sins_e && *ip != ']' && sg->n_sg_in < 16) {
                skip_json_ws(&ip);
                if (*ip == ',') { ip++; continue; }
                if (*ip == '{') {
                  const char *is = ip; skip_json_val(&ip); const char *ie = ip;
                  const char *nm = find_obj_key(is, ie, "name");
                  if (nm && *nm == '"') {
                    const char *np2 = nm; grab_json_string(&np2, sg->in_names[sg->n_sg_in], sizeof sg->in_names[0]);
                  }
                  sg->n_sg_in++;
                } else skip_json_val(&ip);
              }
            }
            const char *sn = find_obj_key(ss, se, "nodes");
            const char *sl = find_obj_key(ss, se, "links");
            if (sn && *sn == '[') {
              const char *sn_e = sn; skip_json_val(&sn_e);
              sg->nodes = (lg_node_t *)calloc(128, sizeof(lg_node_t));
              if (sg->nodes) sg->n_nodes = parse_lg_nodes(sn, sn_e, sg->nodes, 128);
            }
            if (sl && *sl == '[') {
              const char *sl_e = sl; skip_json_val(&sl_e);
              sg->links = (lg_link_t *)calloc(512, sizeof(lg_link_t));
              if (sg->links) sg->n_links = parse_lg_links(sl, sl_e, sg->links, 512);
            }
            if (sg->uuid[0] && sg->n_nodes > 0) n_sgs++;
          }
        }
      }
      info->subgraph_count = n_sgs;

      // Flatten subgraph instances into main nodes[] & links[], rewiring inputNode(-10) to parent producers!
      int orig_n_nodes = n_nodes;
      int sg_inst_idx = 0;
      for (int i = 0; i < orig_n_nodes; i++) {
        const lg_subgraph_t *sg = NULL;
        for (int s = 0; s < n_sgs; s++) {
          if (strcmp(nodes[i].type, sgs[s].uuid) == 0) { sg = &sgs[s]; break; }
        }
        if (!sg) continue;
        sg_inst_idx++;
        int id_base   = sg_inst_idx * 10000;
        int link_base = sg_inst_idx * 100000;

        // Map subgraph input slot index k -> parent producer (from_node, from_slot)
        int parent_from_node[16], parent_from_slot[16];
        for (int k = 0; k < 16; k++) { parent_from_node[k] = -1; parent_from_slot[k] = 0; }
        for (int k = 0; k < sg->n_sg_in && k < 16; k++) {
          for (int pi = 0; pi < nodes[i].n_ins; pi++) {
            if (strcmp(nodes[i].in_names[pi], sg->in_names[k]) == 0) {
              const lg_link_t *plk = find_lg_link(links, n_links, nodes[i].in_link_ids[pi]);
              if (plk) {
                parent_from_node[k] = plk->from_node;
                parent_from_slot[k] = plk->from_slot;
              }
              break;
            }
          }
        }

        // Inline inner links (remapping node & link IDs; rewiring origin_id == -10 to parent producer!)
        for (int li = 0; li < sg->n_links && n_links < LG_MAX_LINKS; li++) {
          lg_link_t L = sg->links[li];
          L.id += link_base;
          if (L.from_node < 0) {
            if (L.from_slot >= 0 && L.from_slot < 16 && parent_from_node[L.from_slot] >= 0) {
              L.from_node = parent_from_node[L.from_slot];
              L.from_slot = parent_from_slot[L.from_slot];
            }
          } else {
            L.from_node += id_base;
          }
          if (L.to_node >= 0) L.to_node += id_base;
          links[n_links++] = L;
        }
        // Inline inner nodes
        for (int ni = 0; ni < sg->n_nodes && n_nodes < LG_MAX_NODES; ni++) {
          lg_node_t nd = sg->nodes[ni];
          nd.id += id_base;
          for (int ii = 0; ii < nd.n_ins; ii++) nd.in_link_ids[ii] += link_base;
          nodes[n_nodes++] = nd;
        }
      }

      // Pass 1: Detect modality, checkpoints, LoRAs, dims/frames/duration/bpm/steps/seed, LoadImage
      for (int i = 0; i < n_nodes; i++) {
        const lg_node_t *nd = &nodes[i];
        const char *nt = nd->type;
        detect_modality_from_type(nt, &has_music, &has_3d, &has_video);

        if (ci_has(nt, "LoadImage")) {
          info->needs_image_input = 1;
          if (nd->n_wstrs > 0 && !info->input_image_hint[0])
            snprintf(info->input_image_hint, sizeof info->input_image_hint, "%s", nd->wstrs[0]);
        }
        if ((ci_has(nt, "CheckpointLoader") || ci_has(nt, "UNETLoader") || ci_has(nt, "DiffusionModel")) && nd->n_wstrs > 0) {
          if (is_better_checkpoint(nd->wstrs[0], info->extracted_checkpoint, vault))
            snprintf(info->extracted_checkpoint, sizeof info->extracted_checkpoint, "%s", nd->wstrs[0]);
        }
        if ((ci_has(nt, "LoraLoader") || ci_has(nt, "LoraLoaderModelOnly")) && nd->n_wstrs > 0 && info->n_loras < 4) {
          snprintf(info->extracted_loras[info->n_loras], sizeof info->extracted_loras[0], "%s", nd->wstrs[0]);
          info->extracted_lora_strengths[info->n_loras] = (nd->n_wnums > 0) ? (float)nd->wnums[0] : 0.85f;
          info->n_loras++;
        }
        for (int ri = 0; ri < nd->n_rg_loras && info->n_loras < 4; ri++) {
          snprintf(info->extracted_loras[info->n_loras], sizeof info->extracted_loras[0], "%s", nd->rg_loras[ri]);
          info->extracted_lora_strengths[info->n_loras] = nd->rg_strengths[ri];
          info->n_loras++;
        }
        if (ci_has(nt, "TextEncodeAceStepAudio")) {
          if (nd->n_wstrs > 0 && nd->wstrs[0][0])
            snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", nd->wstrs[0]);
          if (nd->n_wstrs > 1 && nd->wstrs[1][0])
            snprintf(info->extracted_lyrics, sizeof info->extracted_lyrics, "%s", nd->wstrs[1]);
          if (nd->n_wnums >= 2 && nd->wnums[1] >= 40 && nd->wnums[1] <= 240)
            info->bpm = (int)nd->wnums[1];
          if (nd->n_wnums >= 3 && nd->wnums[2] >= 1 && nd->wnums[2] <= 600)
            info->duration_sec = (float)nd->wnums[2];
        }
        if (ci_has(nt, "EmptyAceStep") && ci_has(nt, "Audio") && nd->n_wnums >= 1) {
          info->duration_sec = (float)nd->wnums[0];
        } else if ((ci_has(nt, "Wan22ImageToVideoLatent") || ci_has(nt, "LatentVideo")) && nd->n_wnums >= 2) {
          info->width  = (int)nd->wnums[0];
          info->height = (int)nd->wnums[1];
          if (nd->n_wnums >= 3) info->frames = (int)nd->wnums[2];
        } else if (ci_has(nt, "Empty") && ci_has(nt, "Latent") && !ci_has(nt, "Structure") && nd->n_wnums >= 2) {
          info->width  = (int)nd->wnums[0];
          info->height = (int)nd->wnums[1];
        }
        if (ci_has(nt, "KSampler") && !ci_has(nt, "Select") && nd->n_wnums >= 2) {
          info->seed  = (uint32_t)nd->wnums[0];
          info->steps = (int)nd->wnums[1];
        }
        if ((ci_has(nt, "Flux2Scheduler") || ci_has(nt, "BasicScheduler")) && nd->n_wnums >= 1) {
          int st_v = (int)nd->wnums[0];
          if (st_v > 0 && st_v <= 100) info->steps = st_v;
          if (ci_has(nt, "Flux2Scheduler") && nd->n_wnums >= 3) {
            info->width = (int)nd->wnums[1];
            info->height = (int)nd->wnums[2];
          }
        }
        if (ci_has(nt, "RandomNoise") && nd->n_wnums >= 1 && nd->wnums[0] > 0) {
          info->seed = (uint32_t)((uint64_t)nd->wnums[0] & 0xFFFFFFFFu);
        }
      }

      // Pass 2: Backward link tracing from sampler/guider positive & negative inputs!
      for (int i = 0; i < n_nodes; i++) {
        const lg_node_t *nd = &nodes[i];
        const char *nt = nd->type;
        if (!ci_has(nt, "KSampler") && !ci_has(nt, "CFGGuider") && !ci_has(nt, "BasicGuider") && !ci_has(nt, "SamplerCustom"))
          continue;
        for (int ii = 0; ii < nd->n_ins; ii++) {
          const lg_link_t *lk = find_lg_link(links, n_links, nd->in_link_ids[ii]);
          if (!lk) continue;
          if (strcmp(nd->in_names[ii], "positive") == 0 || strcmp(nd->in_names[ii], "conditioning") == 0) {
            char pbuf[768] = {0};
            if (trace_lg_prompt(nodes, n_nodes, links, n_links, lk->from_node, lk->from_slot, pbuf, sizeof pbuf, 0) && pbuf[0]) {
              snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", pbuf);
            }
          } else if (strcmp(nd->in_names[ii], "negative") == 0) {
            char nbuf[768] = {0};
            if (trace_lg_prompt(nodes, n_nodes, links, n_links, lk->from_node, lk->from_slot, nbuf, sizeof nbuf, 0) && nbuf[0]) {
              snprintf(info->extracted_neg_prompt, sizeof info->extracted_neg_prompt, "%s", nbuf);
            }
          }
        }
      }

      // Pass 3: Fallback if no sampler link carried text (e.g. standalone encoders or PrimitiveStringMultiline)
      if (!info->extracted_prompt[0]) {
        for (int i = 0; i < n_nodes; i++) {
          const lg_node_t *nd = &nodes[i];
          const char *nt = nd->type;
          if (ci_has(nt, "MarkdownNote") || strcmp(nt, "Note") == 0) continue;
          if ((ci_has(nt, "TextEncodeQwenImage") || ci_has(nt, "CLIPTextEncode") ||
               ci_has(nt, "PrimitiveString") || ci_has(nt, "Prompt")) && nd->n_wstrs > 0 && nd->wstrs[0][0]) {
            if (strlen(nd->wstrs[0]) > strlen(info->extracted_prompt))
              snprintf(info->extracted_prompt, sizeof info->extracted_prompt, "%s", nd->wstrs[0]);
            if (ci_has(nt, "TextEncodeQwenImage") && nd->n_wstrs > 1 && !info->extracted_neg_prompt[0])
              snprintf(info->extracted_neg_prompt, sizeof info->extracted_neg_prompt, "%s", nd->wstrs[1]);
          }
        }
      }

      // Emit flattened canonical ComfyUI API JSON!
      int out_n = snprintf(out_api_json, out_api_cap, "{");
      for (int i = 0; i < n_nodes && (size_t)out_n + 512 < out_api_cap; i++) {
        const lg_node_t *nd = &nodes[i];
        // Skip subgraph wrapper shells now that their inner nodes are inlined!
        int is_sg_shell = 0;
        for (int s = 0; s < n_sgs; s++) if (strcmp(nd->type, sgs[s].uuid) == 0) { is_sg_shell = 1; break; }
        if (is_sg_shell) continue;

        char ect[192];
        json_esc(nd->type, ect, sizeof ect);
        out_n += snprintf(out_api_json + out_n, out_api_cap - (size_t)out_n,
            "%s\"%d\":{\"class_type\":\"%s\",\"inputs\":{",
            info->node_count ? "," : "", nd->id, ect);
        int first_in = 1;
        for (int k = 0; k < nd->n_ins; k++) {
          const lg_link_t *lk = find_lg_link(links, n_links, nd->in_link_ids[k]);
          if (lk && lk->from_node >= 0) {
            out_n += snprintf(out_api_json + out_n, out_api_cap - (size_t)out_n,
                "%s\"%s\":[\"%d\",%d]", first_in ? "" : ",", nd->in_names[k], lk->from_node, lk->from_slot);
            first_in = 0;
          }
        }
        if (nd->n_wstrs > 0 && nd->wstrs[0][0] && !ci_has(nd->type, "MarkdownNote")) {
          char ew[1024];
          json_esc(nd->wstrs[0], ew, sizeof ew);
          out_n += snprintf(out_api_json + out_n, out_api_cap - (size_t)out_n,
              "%s\"value\":\"%s\"", first_in ? "" : ",", ew);
        }
        out_n += snprintf(out_api_json + out_n, out_api_cap - (size_t)out_n, "}}");
        info->node_count++;
      }
      snprintf(out_api_json + out_n, out_api_cap - (size_t)out_n, "}");
    }

    for (int s = 0; s < n_sgs; s++) { free(sgs[s].nodes); free(sgs[s].links); }
    free(sgs); free(nodes); free(links);
  }

  // Final modality decision (priority: music > 3d > video > image)
  if (has_music)      snprintf(info->modality, sizeof info->modality, "music");
  else if (has_3d)    snprintf(info->modality, sizeof info->modality, "3d");
  else if (has_video) snprintf(info->modality, sizeof info->modality, "video");
  else                snprintf(info->modality, sizeof info->modality, "image");

  // Resolve checkpoints and LoRAs across ALL local + network storage roots (including model-family aliases!)
  if (vault) {
    if (info->extracted_checkpoint[0]) {
      const ec_storage_asset_t *a = ec_storage_find(vault, EC_ASSET_CHECKPOINT, info->extracted_checkpoint);
      if (a) snprintf(info->resolved_checkpoint, sizeof info->resolved_checkpoint, "%s", a->path);
    }
    for (int i = 0; i < info->n_loras; i++) {
      const ec_storage_asset_t *a = ec_storage_find(vault, EC_ASSET_LORA, info->extracted_loras[i]);
      if (a) snprintf(info->resolved_loras[i], sizeof info->resolved_loras[0], "%s", a->path);
    }
  }
  info->ok = (info->node_count > 0) ? 1 : 0;
  if (!info->ok) snprintf(info->error, sizeof info->error, "no valid ComfyUI nodes found");
  return info->ok ? 0 : -1;
}
