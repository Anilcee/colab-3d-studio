# Colab 3D Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Anilcee/colab-3d-studio/blob/main/notebooks/Colab_3D_Studio.ipynb)

**Colab Pro GPU (L4 / A100)** üzerinde çalışan, tarayıcı tabanlı **Three.js Web Stüdyosu**, **OpenCV Multi-View Hizalama & Auto-QA**, **Pixal3D MV / TRELLIS.2** üretim hattı, **Make-It-Animatable + SkinTokens** otomatik iskeletlendirme ve **yerel AI Ajan Skill'i** içeren açık kaynak 3D asset üretim sistemi.

## Özellikler

- **Sıfır Yerel GPU Gereksinimi:** 3 hücrelik ince Colab defteri (`notebooks/Colab_3D_Studio.ipynb`) ile Google Drive ağırlık önbellekli bulut üretim.
- **Tripo/Meshy Tarzı Web Stüdyosu:** FastAPI + Three.js ES Modules (Node/npm derlemesi gerektirmez). Wireframe, PBR, İskelet (`SkeletonHelper`) ve yerleşik test animasyonları (`A-Pose`, `Idle`, `Walk`, `Run`, `Jump`, `Wave`).
- **OpenCV Görsel Cetvel (`studio3d/cv_tools.py`):**
  - *Pre-Flight Auto-Align:* Ön/Sağ/Arka/Sol A-pose görsellerini üretim öncesi otomatik aynı taban çizgisine ve ölçeğe hizalar.
  - *Post-Gen Auto-QA:* Üretilen GLB'yi referans çizimlerle karşılaştırıp Silüet IoU % skoru, renkli Fark Isı Haritası (`qa_heatmap.png`) ve Y-kesit bacak/uzuv ayrım kontrolü çıkarır.
- **VRAM Güvenli İzole `uv` Worker'ları:** Üretim (`venv_gen`, Python 3.12) ve iskeletlendirme (`venv_rig`, Python 3.11) ayrı alt süreçlerde çalışır; iş bitince 24 GB VRAM tamamen boşalır.
- **Yerel Agent Skill (`skills/studio3d/`):** Antigravity veya Claude Code içinden uzaktaki Colab sunucusuna bağlanıp doğrudan oyun projenizin klasörüne rigli `.glb` indirebilirsiniz.

## Yerel Bilgisayarda Demo Moduyla Deneme

GPU olmadan tüm Web Stüdyosunu, OpenCV hizalamasını ve Three.js iskelet/animasyon oynatıcısını yerelde açmak için:

```bash
pip install -e ".[dev]"
python -m studio3d.server --demo
```

Tarayıcıda `http://127.0.0.1:8000` adresini açın.

## Testleri Çalıştırma

```bash
pytest -v
```
