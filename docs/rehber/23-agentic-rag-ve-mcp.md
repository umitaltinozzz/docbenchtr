# Agentic RAG ve RAG'in bir araç olarak verilmesi (MCP)

## Tek cümlelik tanım

Agentic RAG, LLM'in erişimi tek adımda değil araç çağrılarıyla, planlama ve yansıma döngüsü içinde kendisinin yürütmesidir; MCP/HTTP sarmalayıcıları ise bu arama yeteneğini ajana standart bir araç olarak sunar.

## Nasıl çalışır

1. Arama sistemi `search(query, document_id, k)` arayüzüyle MCP sunucusu ve HTTP API olarak sarılır.
2. Ajan, omurga LLM'e verilen araç şemalarını görerek hangi aramayı ne zaman yapacağına karar verir.
3. **Grep ajanı:** Yalnız `grep(regex)` ve `read_page(n)` araçlarını kullanır; sonuç sayısı, satır ve karakter sınırına uyar.
4. **K1:** PageIndex ajanıyla aynı denetleyiciyi ve bütçeyi kullanır; arama aracı Hybrid'dir.
5. Ajan nihai sayfa sıralamasını verir; ziyaret edilen, sıralanan ve atıf yapılan sayfalar ayrı kaydedilir.

## Şekil talebi

<!-- ŞEKİL: agentic-mcp — Solda "Ajan (LLM)" kutusu; ortada "MCP / HTTP araç katmanı" kutusu; sağda üç ayrı araç kutusu: "grep(regex)", "read_page(n)", "Hybrid search(query, document_id, k)"; ajan ile katman arasında gidiş-dönüş okları ve üstte "8 çağrı / 60.000 giriş token bütçesi" etiketi. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Tek seferlik aramanın yetmediği, ajanın önce desen arayıp sonra sayfa okuyarak veya aramayı yineleyerek kanıt topladığı durumlarda; RAG'in başka bir uygulamaya araç olarak bağlanmasında.
- **İşe yaramaz:** Ajan döngüsü yavaş ve pahalıdır; bütçe tükenirse kısmi liste döner veya hata oluşur. Ajanın keşif sırası nihai kanıt sıralaması değildir. Araç çıktısı sınırlanmazsa bağlam taşar.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de bu aileyi sistem 17 K1 Agentic Hybrid ve sistem 3 Grep ajanı temsil eder (Brief §5). Tüm çevrim içi LLM erişim sistemleri gibi bunlar da sorgu başına 8 çağrı, 60.000 giriş ve 8.192 çıkış token'ı tavanına tabidir (Brief §5.1). Araç sarmalayıcıları `tools/` altında hazırlanır; ajanların kararlılığı 100 soruluk alt kümede iki ek yürütmeyle izlenir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5, §6
- DocBenchTR v1 Denetim Raporu — K4–K6, Ö20
- [Google Cloud Codelab — Building Agents with RAG](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/7-advanced-agent-capabilities/building-agents-with-retrieval-augmented-generation?hl=en)
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (Agentic_RAG, adaptive_retrieval)
