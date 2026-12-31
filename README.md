# Colab 3D Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Anilcee/colab-3d-studio/blob/main/notebooks/Colab_3D_Studio.ipynb)

**Colab Pro GPU (L4 / A100)** üzerinde çalışan, tarayıcı tabanlı **Three.js Web Stüdyosu**, **OpenCV Multi-View Hizalama & Auto-QA**, **Pixal3D MV / TRELLIS.2** üretim hattı, **Make-It-Animatable + SkinTokens** otomatik iskeletlendirme ve **yerel AI Ajan Skill'i** içeren açık kaynak 3D asset üretim sistemi.

## Özellikler

- **Sıfır Yerel GPU Gereksinimi:** 3 hücrelik ince Colab defteri (`notebooks/Colab_3D_Studio.ipynb`) ile Google Drive ağırlık önbellekli bulut üretim.
- **Tripo/Meshy Tarzı Web Stüdyosu:** FastAPI + Three.js ES Modules (Node/npm derlemesi gerektirmez). Wireframe, PBR, İskelet (`SkeletonHelper`) ve yerleşik test animasyonları (`A-Pose`, `Idle`, `Walk`, `Run`, `Jump`, `Wave`).
- **OpenCV Görsel Cetvel (`studio3d/cv_tools.py`):**
  - *Pre-Flight Auto-Align:* Ön/Sağ/Arka/Sol A-pose görsellerini üretim öncesi otomatik aynı taban çizgisine ve ölçeğe hizalar.
  - *Post-Gen Auto-QA:* Üretilen GLB'yi referans çizimlerle karşılaştırıp Silüet IoU % skoru, renkli Fark Isı Haritası (`qa_heatmap.png`) ve Y-kesit bacak/uzuv ayrım kontrolü çıkarır.
- **VRAM Güvenli İzole `uv` Worker'ları:** Üretim (`venv_gen`, Python 3.12) ve iskeletlendirme (`venv_rig`, Python 3.11) ayrı alt süreçlerde çalışır; Pixal3D ardışık üretimler için bellekte kalır ve rig başlamadan önce kapanır.
- **Yerel Agent Skill (`skills/studio3d/`):** Antigravity veya Claude Code içinden uzaktaki Colab sunucusuna bağlanıp doğrudan oyun projenizin klasörüne rigli `.glb` indirebilirsiniz.

## Colab'da hızlı başlangıç

Üçüncü hücrede iki seçenek varsayılan olarak açıktır.

- **PRELOAD_PIXAL_MV** stüdyo açılırken çok açılı Pixal3D modelini arka planda hazırlar. Hazırlık sürerken görselleri seçebilirsiniz. Üretim ve rig işleri aynı GPU kuyruğunda bekler. Yalnızca rig, tek görsel veya TRELLIS.2 kullanacaksanız ön yüklemeyi kapatın. İlk çalıştırma model dosyalarını indirebilir ve GPU süresi tüketir.
- **LOCAL_SSD** Pixal3D ve yardımcı modellerin gerekli ağırlıklarını Colab makinesine kopyalar. Kaynaklar Drive'da kalır. Kopyalamadan sonra 10 GiB boş alan kalmayacaksa işlem Drive üzerinden devam eder. Aynı makinede yarım kalan aktarımlar devam edebilir. Yeni bir Colab makinesinde yerel kopya yeniden oluşturulur.

Aynı Pixal3D motoru art arda üretimlerde bellekte kalır. Motor değiştiğinde, rig veya animasyon başladığında ya da stüdyo kapandığında süreç sonlanır. Ön yükleme başarısız olursa üretim sırasında yeniden denenir. Üstteki durum satırının üzerine gelerek ön yükleme sürelerini görebilirsiniz. İlk açılış süresi Drive hızına bağlıdır.

## NVIDIA Kimodo ile metinden animasyon

Yeni hareket üretmek için [Meta Llama 3 8B Instruct erişimini](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) alın. Aynı hesaptan [okuma anahtarı](https://huggingface.co/settings/tokens) oluşturup Colab Secrets içine HF_TOKEN adıyla kaydedin ve defter erişimini açın. Hazır hareketler ve önceden kaydedilmiş Kimodo çıktıları bu anahtarı gerektirmez.

Colab GPU oturumunda rigli bir GLB seçin. Sadece animasyon üretecekseniz 3. hücrede **PRELOAD_PIXAL_MV** seçeneğini kapatın. Animasyon kaynağından **NVIDIA Kimodo** seçip tek bir İngilizce cümle girin. Örneğin `A person steps forward and slowly raises both hands`.

- Süre 1–10 saniye, aday sayısı 1–4. Her aday 30 FPS olarak ayrı bir klibe aktarılır. Yeni GLB orijinal rig üzerinden üretilir. Daha önce gömülen klipleri korumak istiyorsanız önce mevcut animasyonlu GLB’yi indirin.
- İlk kullanımda ayrı Python ortamı, model ve metin kodlayıcısı indirilir. Drive alanı ve GPU süresi kullanır. T4 için metin kodlayıcısı CPU’ya alınır ve yeterli sistem belleği gerekir. İskeletlendirme ortamı bulunamazsa Blender ayrıca kurulur.
- Aynı komut ve üretim ayarlarıyla farklı karakterlerde kayıtlı SOMA hareketi yeniden kullanılır. Yeni bir varyasyon için seed değerini değiştirin. Komut ve ayarlar modelin kayıt dosyasında saklanır.
- [Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) hareketleri insansı gövdeye aktarılır. Parmak, kuyruk ve nesne temasları ayrıca işlenmez. [NVIDIA kaynak kodu](https://github.com/nv-tlabs/kimodo) ve [model lisansı](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) ayrı koşullara tabidir.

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
