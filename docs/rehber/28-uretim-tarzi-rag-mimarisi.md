# Üretim tarzı RAG mimarisi (MinIO, Tika, OpenSearch, Qdrant örneği)

## Tek cümlelik tanım

Üretim tarzı RAG mimarisi, belge depolama, çıkarım, dizinleme ve aramayı ayrı servisler olarak `docker compose` içinde çalıştıran örnek bir dağıtım düzenidir.

## Nasıl çalışır

1. PDF'ler S3 uyumlu nesne deposu **MinIO**'ya yüklenir.
2. **Tika** servisi belgelerden sayfa metnini ve metadata'yı çıkarır; metinsiz sayfalar OCR katmanından geçirilir.
3. Çıkarılan metin parçalanır ve E5 ile vektörleştirilir.
4. **OpenSearch** sözcüksel (BM25 + k-NN) dizini, **Qdrant** vektör dizinini barındırır.
5. Sorgu, OpenSearch ve Qdrant sonuçlarını RRF ile birleştirip sayfa sıralaması döndürür; aynı arama katmanı MCP/HTTP aracı olarak da sunulabilir.

## Şekil talebi

<!-- ŞEKİL: uretim-mimarisi — Solda "MinIO (PDF)" kutusu → "Tika (çıkarım)" → "Parçalama + E5"; sonra iki paralel dal: "OpenSearch (BM25 + k-NN)" ve "Qdrant (vektör)"; sağda "RRF → sayfa sıralaması → MCP/HTTP"; tüm kutular kesik çizgili "docker compose" sınırı içinde. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Küçük bir demo veya tek düğümlü kurulumda bileşenleri gerçek servis sınırlarıyla göstermek ve denemek için; yöntemlerin aynı arama arayüzü altında toplanmasında.
- **İşe yaramaz:** Üretimde tek düğüm tek hata noktasıdır; servis sayısı arttıkça yapılandırma, yedekleme, güvenlik ve gözlemlenebilirlik yükü büyür. Bu örnek, benchmark'ta ölçülen sistemlerin yerine geçmez ve performans sonucu olarak okunmamalıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

Bu örnek v1'de leaderboard dışında tutulur; sistem veya eksen puanı ölçülmüyor. Brief §6 uyarınca yerelde çalıştırılıp rehberde mimari örnek olarak gösterilir; arama katmanının MCP/HTTP sarmalayıcıları `tools/` altında ortaklaştırılır. Kurulumun gerçek çalışma durumu ve servis sürümleri yayımlanmadan önce doğrulanmalıdır.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6, §9
- [Apache Tika](https://github.com/apache/tika)
- DocBenchTR araştırma notu — Yöntem repoları §2.4
- [DocBenchTR ilgili çalışmalar — Resmî Gazete hybrid RAG](https://www.mdpi.com/2076-3417/16/21/10554)
