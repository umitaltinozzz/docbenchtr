# RAG = ajan hafızası

## Tek cümlelik tanım

RAG, modelin dışındaki belge koleksiyonundan kanıt getiren grounding katmanıdır; ajan hafızası ise oturumlar arası durum ve deneyim tutan, yazma ve güncelleme döngüsü olan ayrı bir katmandır — ikisi sık karıştırılsa da aynı şey değildir.

## Nasıl çalışır

1. **Belge erişimi (RAG):** Paylaşılan, değişmeyen bir derlemden sorguya göre kanıt getirilir; kaynak atıfla izlenir.
2. **Hafıza katmanı:** Ajanın oturum özetleri, kullanıcı tercihleri veya geçmiş deneyimleri çıkarılıp saklanır.
3. Hafıza türleri buffer, özet, episodic, semantic, entity/kural gibi başlıklarla ayrılır.
4. Geri çağırmada hibrit arama veya vektör veritabanı kullanılabilir; ancak yazma, birleştirme ve güncelleme RAG getirmesinden farklıdır.
5. Bir ajan, RAG'i MCP/HTTP araması olarak çağırabilir; bu bir araç erişimidir, kalıcı hafıza yazımı değildir.

## Şekil talebi

<!-- ŞEKİL: rag-vs-hafiza — İki sütun: solda "RAG / belge erişimi" kutusu (stateless, paylaşılan derlem, kaynak atıflı, tek yönlü ok); sağda "Ajan hafızası" kutusu (stateful, kullanıcıya özel, yaz-oku-güncelle döngüsü); ortada "MCP / HTTP araç çağrısı" bağlantısı; üstte "RAG ≠ hafıza" notu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Uzun ömürlü bir ajanda geçmiş oturum bilgisini geri çağırmak, kullanıcı tercihlerini korumak veya deneyimden öğrenmek gerektiğinde; belge kanıtı ile hatırlanan durumu ayrı tutmak istediğinde.
- **İşe yaramaz:** Ajan hafızasını "RAG = memory" diye tek katmana indirgemek yanlıştır. Hafıza güncellenebilir ve kullanıcıya özeldir; belge erişimi statik ve paylaşılan derlem üzerindendir. Hafızaya yanlış bilgi yazılırsa sonraki oturumlarda kalıcı hata yayılır.

## DocBenchTR'de sonucu

{{SONUÇ}}

Bu konu v1'de doğrudan ölçülmüyor: DocBenchTR statik, tek turlu, kullanıcı hafızası olmayan belge erişimini değerlendirir ve bir ajan hafızası benchmark'ı değildir (Denetim notu; araştırma notu §3.3). Rehberdeki bağlantı, sistemlerin `tools/` altında MCP/HTTP aracı olarak sunulmasıyla örneklenir; Google Cloud resmî metinleri RAG ile ajan hafızasını eşitlemez.

## Kaynaklar

- [Google Cloud — What is AI agent memory?](https://cloud.google.com/discover/ai-agent-memory)
- [Google Cloud — Core concepts of AI agents](https://cloud.google.com/resources/core-concepts-ai-agents)
- [Google Cloud Blog — Long-term AI agent memory in AlloyDB and Memorystore](https://cloud.google.com/blog/products/databases/implementing-long-term-ai-agent-memory-in-alloydb-and-memorystore)
- [Google Cloud Tech — RAG is not agent memory (YouTube)](https://www.youtube.com/watch?v=RvJ6UpR2oj8)
- DocBenchTR araştırma notu — RAG teknik katalogları §3
