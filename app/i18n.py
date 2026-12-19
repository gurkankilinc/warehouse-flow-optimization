"""Turkish / English strings for the dashboard.

Kept in one table so a missing translation is obvious rather than silently
falling back to a half-translated page. ``t(key)`` raises in neither language:
an unknown key returns the key itself, which shows up loudly in the UI.
"""

from __future__ import annotations

LANGUAGES = {"tr": "Türkçe", "en": "English"}

STRINGS: dict[str, dict[str, str]] = {
    # ---------------- shell ----------------
    "app_title": {
        "tr": "Depo Akış Optimizasyonu",
        "en": "Warehouse Flow Optimization",
    },
    "app_subtitle": {
        "tr": "Tahmine dayalı raf yerleşimi, teslim süresi bilinçli sevkiyat ve toplama "
              "rotası — bir dağıtım merkezinin olay simülasyonu üzerinde ölçüldü.",
        "en": "Forecast-driven slotting, deadline-aware dispatch and pick routing — "
              "measured on a discrete-event simulation of a distribution centre.",
    },
    "language": {"tr": "Dil", "en": "Language"},
    "sidebar_facility": {"tr": "Tesis", "en": "Facility"},
    "slots": {"tr": "Raf gözü", "en": "Storage slots"},
    "skus": {"tr": "Ürün çeşidi (SKU)", "en": "SKUs"},
    "orders_window": {"tr": "Sipariş (pencere)", "en": "Orders (window)"},
    "occupancy": {"tr": "Doluluk", "en": "Occupancy"},
    "calibration_source": {"tr": "Talep kalibrasyon kaynağı", "en": "Demand calibration source"},
    "artifacts_missing": {
        "tr": "Eğitilmiş model dosyaları bulunamadı. Şunu çalıştırın: "
              "`python -m src.experiments.run_comparison`",
        "en": "Trained artefacts not found. Run: "
              "`python -m src.experiments.run_comparison`",
    },
    "no_results_yet": {
        "tr": "Henüz deney sonucu yok. Şunu çalıştırın: "
              "`python -m src.experiments.run_comparison`",
        "en": "No experiment results yet. Run: "
              "`python -m src.experiments.run_comparison`",
    },

    # ---------------- tabs ----------------
    "tab_overview": {"tr": "Genel Bakış", "en": "Overview"},
    "tab_warehouse": {"tr": "Depo", "en": "Warehouse"},
    "tab_map": {"tr": "Optimizasyon Haritası", "en": "Optimization Map"},
    "tab_journey": {"tr": "Sipariş Yolculuğu", "en": "Order Journey"},
    "tab_putaway": {"tr": "Mal Kabul", "en": "Putaway"},
    "tab_whatif": {"tr": "What-If & ROI", "en": "What-If & ROI"},
    "tab_erp": {"tr": "Canlı ERP Yükle", "en": "ERP Upload"},
    "tab_replay3d": {"tr": "3B Tekrar Oynatıcı", "en": "3D Replay"},
    "tab_results": {"tr": "Sonuçlar", "en": "Results"},

    # ---------------- overview ----------------
    "ov_problem_h": {"tr": "Problem", "en": "The problem"},
    "ov_problem": {
        "tr": "Bir dağıtım merkezi her gün iki soru sorar. **Çıkışta:** elindeki teslim "
              "süreli siparişleri hangi sırayla, hangi gruplamayla ve hangi rotayla "
              "toplayacak? **Girişte:** mal kabule gelen paleti hangi rafa koyarsa, o "
              "ürünün önümüzdeki haftalarda üreteceği toplama işi en ucuz olacak?\n\n"
              "Birincisi çevrimiçi bir çizelgeleme, ikincisi kısıtlı bir atama problemi. "
              "İkisini birbirine bağlayan şey bir tahmindir: neyin toplanacağını "
              "öngörmeden stoğu iyi yerleştiremezsiniz.",
        "en": "A distribution centre asks two questions every day. **Outbound:** which "
              "order gets picked next, batched with what, and in what sequence are the "
              "stops visited? **Inbound:** a pallet arrives at goods-in — which slot "
              "should it go to, so the picks it generates over the coming weeks are as "
              "cheap as possible?\n\n"
              "The first is an online scheduling problem, the second a constrained "
              "assignment problem. What links them is a forecast: you cannot place stock "
              "well without a view of what will be picked.",
    },
    "ov_goal_h": {"tr": "Hedef", "en": "The goal"},
    "ov_goal": {
        "tr": "Tek bir sayıyı iyileştirmek: **siparişlerin yüzde kaçı kendisine söz "
              "verilen kamyona yetişiyor.** Yürüme mesafesi, tur sayısı ve toplayıcı "
              "doluluğu bunun altındaki ara metriklerdir.\n\n"
              "Karşılaştırma tabanı zayıf seçilmedi: rastgele bir yerleşimi yenmek hiçbir "
              "şey kanıtlamaz. Taban, yetkin depoların gerçekten kullandığı yöntemler — "
              "ABC yerleştirme, EDD sevkiyat ve S-shape rota.",
        "en": "To move one number: **what share of orders leave on the truck they were "
              "promised.** Walking distance, tour count and picker utilisation are the "
              "intermediate metrics underneath it.\n\n"
              "The baseline is not a strawman — beating a random layout would prove "
              "nothing. It is what competent warehouses actually do: ABC slotting, "
              "earliest-due-date dispatch and S-shape routing.",
    },
    "ov_solution_h": {"tr": "Çözüm", "en": "The solution"},
    "ov_solution": {
        "tr": "Gerçekten tahmin gereken yerde makine öğrenmesi, kararın yapısı olan yerde "
              "klasik optimizasyon. Pekiştirmeli öğrenme değerlendirildi ve elendi: durum "
              "uzayı çok büyük, ödül seyrek ve gecikmeli, ve ortaya çıkan politikayı "
              "onaylayacak operasyon müdürüne açıklamak neredeyse imkânsız.",
        "en": "Machine learning where a prediction is genuinely needed, classical "
              "optimization where the decision has structure worth exploiting. "
              "Reinforcement learning was considered and rejected: the state space is "
              "enormous, the reward sparse and delayed, and the resulting policy is "
              "nearly impossible to explain to the operations manager who has to approve "
              "it.",
    },
    "ov_headline_h": {"tr": "Sonuç", "en": "The outcome"},
    "ov_reco_h": {"tr": "Öneriler", "en": "Recommendations"},
    "ov_reco": {
        "tr": "Ölçümlerin işaret ettiği eylem sırası — en yüksek getiriden en düşüğe:\n\n"
              "1. **Sevkiyat kuralını değiştirin (triage).** Kod değişikliği küçük, "
              "kazanç en büyük: kaçırılan kamyonlar tek başına %13,7'den %3,6'ya iniyor "
              "(−%73). Yeni veri, yeni model veya yeni donanım gerektirmez.\n"
              "2. **Sonra yükleme tarafına bakın.** Triage'dan sonra kalan kaçırmaların "
              "%73-81'i toplamadan değil yüklemeden kaynaklanıyor. Hâlâ kurtarılabilecek "
              "siparişleri önce yüklemek tek başına +1,6 puan değerinde ve ölçülen en "
              "güvenilir kazanç. *Ekip kapasitesinin* ne kadar değer taşıdığı taranmadı: "
              "yükleme sabitleri varsayım.\n"
              "3. **Çapraz koridorlarınızı sayın.** Tek çapraz koridorlu bir blokta rota "
              "optimizasyonu tam olarak %0 kazandırır. Bu bir yazılım değil, "
              "yerleşim planı kararıdır.\n"
              "4. **Gruplama ve rotayı birlikte devreye alın.** Yürüme mesafesinde %7,7 "
              "kazanç; triage'ın gruplamayı bozmasından doğan kaybı da telafi eder. Tek "
              "başına bir servis seviyesi kazancı göstermiyor.\n"
              "5. **Yerleştirmeyi en sona bırakın.** Yalnızca geçmişi gören bir tahminle "
              "ölçülen kazanç +0,05 puan, yani sıfırdan ayırt edilemiyor. Stok taşıma "
              "maliyeti modellenmeden yatırım kararı verilmemeli.\n"
              "6. **SLA risk skorunu sevkiyat önceliğine bağlamayın.** Çevrimdışı sıralama "
              "metrikleri daha iyi olmasına rağmen sonucu kötüleştiriyor (kullanmamak "
              "lehine +0,9 puan). Skoru operatöre *uyarı* olarak göstermek makul olabilir, "
              "ama sıraya otomatik müdahale ettirmek değil.",
        "en": "The order of action the measurements point to — highest return first:\n\n"
              "1. **Change the dispatch rule (triage).** Small code change, largest gain: "
              "missed trucks fall from 13.7% to 3.6% on its own (−73%). Needs no new "
              "data, no model and no hardware.\n"
              "2. **Then look at the loading side.** After triage, 73-81% of the remaining "
              "misses are caused by loading, not picking. Loading the still-savable orders "
              "first is worth +1.6 points on its own, the most reliable gain measured. What "
              "*crew capacity* is worth was not swept: the loading constants are "
              "assumptions.\n"
              "3. **Count your cross aisles.** In a single-block layout, routing "
              "optimisation is worth exactly 0%. That is a layout decision, not a "
              "software one.\n"
              "4. **Deploy batching and routing together.** 7.7% off walking distance, and "
              "it repays the batching that triage breaks up. On its own it shows no "
              "service-level gain.\n"
              "5. **Leave slotting until last.** With a forecast that sees only the past "
              "the measured gain is +0.05 points, indistinguishable from zero. Do not "
              "commit to it without first modelling what relocating stock costs.\n"
              "6. **Do not wire the SLA risk score into dispatch priority.** Despite "
              "better offline ranking metrics it makes things worse (+0.9 points in "
              "favour of not using it). Showing the score to an operator as a *warning* "
              "may be reasonable; letting it reorder the queue automatically is not.",
    },
    "ov_honest_h": {"tr": "İşe yaramayanlar", "en": "What did not work"},
    "ov_honest": {
        "tr": "Şu an üç ML bileşeninin hiçbiri uçtan uca sonucu iyileştirdiği gösterilmiş "
              "değil, ve üçü de kanıtıyla birlikte repoda duruyor:\n\n"
              "- **Talep tahmini:** bir-gün-ilerisi doğrulukta en iyi naif kuralı %12,4 "
              "geçiyor, ama beslediği tek şey olan yerleştirme sıfırdan ayırt edilemiyor.\n"
              "- **Toplama süresi tahmini:** doğrusal regresyon gradient boosting'i geçiyor "
              "(MAE 194,6 sn / 197,9 sn). Sevkiyat kuralına takıldığında kaçırma "
              "%3,37'den %3,42'ye çıkıyor, yani yardım etmiyor.\n"
              "- **SLA risk eskalasyonu:** dört çevrimdışı metrikten üçünde slack'i "
              "yeniyor (karar-içi AUC 0,89 / 0,80), yine de siparişleri eskale etmek "
              "sevkiyatı kötüleştiriyor. Sebep kanıtlanmadı: önceki açıklama (zayıf "
              "sıralama tepesi) artık rakamlara uymuyor.",
        "en": "At this point none of the three ML components has been shown to improve the "
              "end-to-end outcome, and all three remain in the repository with the "
              "evidence:\n\n"
              "- **Demand forecast:** beats the best naive rule by 12.4% one day ahead, but "
              "the only thing it feeds, slotting, is indistinguishable from zero.\n"
              "- **Pick-time prediction:** a linear regression beats gradient boosting "
              "(MAE 194.6 s / 197.9 s). Wired into the dispatch rule it does not help: "
              "misses go from 3.37% to 3.42%.\n"
              "- **SLA-risk escalation:** it beats slack on three of four offline metrics "
              "(within-decision AUC 0.89 / 0.80), yet using it to escalate orders makes "
              "dispatch worse. The cause is not established: the earlier explanation "
              "(weak top of the ranking) no longer fits the numbers.",
    },

    # ---------------- warehouse ----------------
    "wh_layout_h": {"tr": "Tesis planı", "en": "Facility layout"},
    "wh_specs_h": {"tr": "Depo özellikleri", "en": "Warehouse specification"},
    "wh_zones_h": {"tr": "Depolama bölgeleri ve kısıtlar", "en": "Storage zones and constraints"},
    "wh_heat_h": {"tr": "Talep yoğunluğu haritası", "en": "Demand intensity map"},
    "wh_heat_help": {
        "tr": "Her dikdörtgen bir raf gözü sütunu (üç kat birlikte). Renk, o gözde duran "
              "ürünün ölçüm penceresinde kaç kez toplandığını gösterir. İyi bir yerleşimde "
              "sıcak renkler dock'un çevresinde toplanır.",
        "en": "Each rectangle is one rack column (its three levels combined). Colour is how "
              "many times the SKU stored there was picked during the measured window. In a "
              "good layout the hot colours cluster around the dock.",
    },
    "wh_bands_h": {"tr": "Mesafe bandına göre toplama işi", "en": "Pick work by distance band"},
    "wh_bands_help": {
        "tr": "Isı haritası nerede olduğunu gösterir, bu grafik ne kadar olduğunu. Toplama "
              "işinin ne kadarının dock'a yakın bantlarda gerçekleştiği, yerleşimin "
              "kalitesinin tek satırlık özetidir.",
        "en": "The heat map shows where; this shows how much. What share of picking work "
              "happens in the bands nearest the dock is the one-line summary of layout "
              "quality.",
    },
    "wh_abcxyz_h": {"tr": "ABC × XYZ segmentasyonu", "en": "ABC x XYZ segmentation"},
    "wh_abcxyz_help": {
        "tr": "ABC ürünleri hacme, XYZ ise haftalık talebin ne kadar öngörülebilir olduğuna "
              "göre ayırır. Köşegen desen gerçek envanter analizlerinde beklenen sonuçtur: "
              "çok satanlar aynı zamanda istikrarlı olanlardır, uzun kuyruk ise düzensiz.",
        "en": "ABC splits products by volume, XYZ by how predictable their weekly demand "
              "is. The diagonal is what real inventory analyses show: the big sellers are "
              "also the steady ones, and the long tail is erratic.",
    },

    # ---------------- optimization map ----------------
    "map_h": {"tr": "Neyi, nerede, nasıl optimize ediyoruz", "en": "What we optimize, where, and how"},
    "map_intro": {
        "tr": "Sistem iki yarıda dört farklı zaman ölçeğinde karar veriyor: yerleştirme "
              "(haftalık), toplama sevkiyatı (dakikalar), rota (saniyeler) ve yükleme "
              "(kapıda). Her katman farklı bir girdiyi kullanır, farklı bir yöntemle çözülür "
              "ve farklı bir maliyeti düşürür. Kazançlar eşleştirilmiş farkın %95 aralığıyla "
              "okunur: aralığı sıfırı kesen bir kazanç \"≈ 0\" olarak gösterilir, nokta "
              "tahmini olarak değil.",
        "en": "The system makes decisions in two halves on four time scales: placement "
              "(weekly), pick dispatch (minutes), routing (seconds) and loading (at the "
              "door). Each layer consumes a different input, is solved by a different "
              "method, and reduces a different cost. Gains are read from the 95% interval "
              "of the paired difference: a gain whose interval crosses zero is shown as "
              "\"≈ 0\", not as its point estimate.",
    },
    "map_flow_h": {"tr": "Bir siparişin geçtiği aşamalar", "en": "The stages an order passes through"},
    "map_table_h": {"tr": "Katman katman karşılaştırma", "en": "Layer by layer"},
    "map_col_layer": {"tr": "Katman", "en": "Layer"},
    "map_col_horizon": {"tr": "Ölçek", "en": "Horizon"},
    "map_col_decision": {"tr": "Karar", "en": "Decision"},
    "map_col_baseline": {"tr": "Taban yöntem", "en": "Baseline method"},
    "map_col_optimized": {"tr": "Optimize yöntem", "en": "Optimized method"},
    "map_col_gain": {"tr": "Ölçülen kazanç", "en": "Measured gain"},

    # ---------------- journey ----------------
    "jr_h": {"tr": "Bir ürün depodan nasıl en hızlı çıkar?", "en": "How does a product leave the warehouse fastest?"},
    "jr_intro": {
        "tr": "Bir sipariş seçin. Aşağıda o siparişin fiziksel yolculuğunu adım adım "
              "göreceksiniz: hangi raflara gidiliyor, hangi sırayla, ne kadar yürünüyor ve "
              "hangi kamyona yetişmesi gerekiyor.",
        "en": "Pick an order. Below is its physical journey step by step: which racks are "
              "visited, in what sequence, how far the picker walks, and which truck it has "
              "to catch.",
    },
    "jr_select_order": {"tr": "Sipariş", "en": "Order"},
    "jr_service": {"tr": "Servis seviyesi", "en": "Service level"},
    "jr_lines": {"tr": "Kalem", "en": "Lines"},
    "jr_units": {"tr": "Adet", "en": "Units"},
    "jr_deadline": {"tr": "Son hazırlık anı", "en": "Staging deadline"},
    "jr_route_h": {"tr": "Toplama rotası", "en": "Picking route"},
    "jr_route_help": {
        "tr": "Aynı duraklar, iki farklı sırayla. S-shape koridorları sırayla tarar; "
              "NN + 2-opt çapraz koridorları kestirme olarak kullanabilir. Numaralar "
              "ziyaret sırasını gösterir.",
        "en": "The same stops, sequenced two ways. S-shape sweeps the aisles in order; "
              "NN + 2-opt is free to use the cross aisles as shortcuts. The numbers are "
              "the visiting order.",
    },
    "jr_timeline_h": {"tr": "Zaman çizelgesi", "en": "Timeline"},
    "jr_timeline_help": {
        "tr": "Teslim süresi uydurma bir sayı değil: siparişin bindiği kamyonun planlanan "
              "kalkışından hazırlık tamponu düşülerek hesaplanır.",
        "en": "The deadline is not an invented number: it is the planned departure of the "
              "truck the order is assigned to, minus the staging buffer.",
    },
    "jr_stops_h": {"tr": "Duraklar", "en": "Stops"},
    "jr_saving": {"tr": "Rota kazancı", "en": "Route saving"},
    "jr_no_orders": {"tr": "Çizime uygun boyutta sipariş bulunamadı.", "en": "No suitably sized order to draw."},

    # ---------------- putaway ----------------
    "pa_h": {"tr": "Palet geldi. Nereye konmalı?", "en": "A pallet arrived. Where should it go?"},
    "pa_intro": {
        "tr": "Öneri, ürünün kullanmasına izin verilen en yakın raf gözüdür — ne sıklıkla "
              "toplanacağı ve bu toplamaların ne kadar acil olduğu ile ağırlıklandırılır.",
        "en": "The recommendation is the nearest slot the product is allowed to occupy, "
              "weighted by how often it is expected to be picked and how urgent those "
              "picks are.",
    },
    "pa_sku": {"tr": "Gelen ürün", "en": "Incoming SKU"},
    "pa_category": {"tr": "Kategori", "en": "Category"},
    "pa_forecast": {"tr": "Tahmini toplama / pencere", "en": "Forecast picks / window"},
    "pa_urgency": {"tr": "Aynı gün payı", "en": "Same-day share"},
    "pa_constraints": {"tr": "Kısıtlar", "en": "Constraints"},
    "pa_none": {"tr": "yok", "en": "none"},
    "pa_cold": {"tr": "soğuk zincir", "en": "cold chain"},
    "pa_heavy": {"tr": "ağır (zemin kat)", "en": "heavy (ground level)"},
    "pa_recommended": {"tr": "Önerilen göz", "en": "Recommended slot"},
    "pa_baseline_slot": {"tr": "ABC tabanının seçeceği göz", "en": "Slot the ABC baseline would use"},
    "pa_walk": {"tr": "dock'tan yürüme", "en": "walk from dock"},
    "pa_diff": {"tr": "ziyaret başına fark", "en": "difference per visit"},

    # ---------------- shipping: two halves ----------------
    "tab_placement": {"tr": "1 · Yerleştirme", "en": "1 · Placement"},
    "tab_evacuation": {"tr": "2 · Tahliye", "en": "2 · Evacuation"},

    "two_halves_h": {
        "tr": "Sevkiyat tek bir iş değil, iki ayrı problem",
        "en": "Shipping is not one job, it is two problems",
    },
    "two_halves": {
        "tr": "Bir ürünün depodan çıkması iki bağımsız kararın sonucudur ve ikisi farklı "
              "zaman ölçeğinde, farklı verilerle, farklı kişiler tarafından verilir.\n\n"
              "**1. Yerleştirme — mal girişinde verilir, haftalarca etkisini sürdürür.** "
              "Ürün rampaya yakın bir göze mi, uzağa mı konacak? Bu karar bir kez verilir; "
              "bedeli ise o ürün her toplandığında yeniden ödenir.\n\n"
              "**2. Tahliye — sevkiyat anında verilir, dakikalar içinde biter.** Araç "
              "kapıda; hangi sipariş önce toplanacak, neyle gruplanacak, hangi rotayla "
              "gezilecek, ve hazırlanan mal araca hangi sırayla yüklenecek?\n\n"
              "Bu ikisini ayırmak sadece anlatım kolaylığı değil: ölçüm, kaçırılan her "
              "kamyonu bu iki taraftan birine yazıyor — ve sonuç, hangisine yatırım "
              "yapmanız gerektiğini doğrudan söylüyor.",
        "en": "A product leaving the building is the result of two independent decisions, "
              "made on different time scales, from different data, by different people.\n\n"
              "**1. Placement — decided at goods-in, felt for weeks.** Does this product go "
              "in a slot near the ramp or far from it? The decision is made once; the bill "
              "is paid again on every single pick.\n\n"
              "**2. Evacuation — decided at the moment of shipping, over in minutes.** The "
              "vehicle is at the door: which order is picked first, batched with what, "
              "routed how, and in what order does the staged stock go onto the deck?\n\n"
              "Separating them is not a presentational convenience. The measurement "
              "attributes every missed truck to one side or the other — and the answer "
              "tells you directly which one is worth investing in.",
    },

    # --- placement tab ---
    "pl_h": {
        "tr": "Rampaya yakın ne konur, uzağa ne konur?",
        "en": "What goes near the ramp, and what goes far?",
    },
    "pl_intro": {
        "tr": "Bir raf gözünün tek bir maliyeti vardır: dock'a olan yürüme mesafesi. Bir "
              "ürünün tek bir değeri vardır: o mesafeyi kaç kez yürüteceği. Karar kuralı "
              "bu ikisini çarpıp toplamı en aza indirmekten ibarettir.\n\n"
              "Kural şu: **skor = beklenen toplama sayısı × (1 + β × aynı-gün payı)**. "
              "En yüksek skorlu ürün, kullanmasına izin verilen en yakın gözü alır.",
        "en": "A slot has exactly one cost: its walking distance from the dock. A product "
              "has exactly one value: how many times it will make someone walk it. The "
              "decision rule multiplies the two and minimises the sum.\n\n"
              "The rule is **score = expected picks x (1 + beta x same-day share)**. The "
              "highest-scoring product takes the nearest slot it is permitted to occupy.",
    },
    "pl_why_h": {"tr": "Neden bu ürün oraya gitti?", "en": "Why did this product go there?"},
    "pl_beta_h": {"tr": "Aciliyet ağırlığı (β) ne yapıyor?", "en": "What does the urgency weight (beta) do?"},
    "pl_beta_help": {
        "tr": "β = 0 iken kural saf sıklığa döner (klasik ABC). β büyüdükçe, seyrek "
              "satılan ama hep aynı gün çıkması gereken ürünler öne geçer. Kaydırıcıyı "
              "oynatın: kimin kazanıp kimin kaybettiğini canlı görün.",
        "en": "At beta = 0 the rule collapses to pure frequency (classic ABC). As beta "
              "grows, products that sell rarely but always ship same-day move forward. "
              "Move the slider and watch who gains and who loses.",
    },
    "pl_near_h": {"tr": "Rampaya en yakın 15 ürün", "en": "The 15 products nearest the ramp"},
    "pl_far_h": {"tr": "Rampadan en uzak 15 ürün", "en": "The 15 products farthest from the ramp"},
    "pl_profile_h": {"tr": "Mesafeye göre ürün profili", "en": "Product profile by distance"},
    "pl_profile_help": {
        "tr": "Dock'a yaklaştıkça hangi sınıfların yoğunlaştığı, kuralın gerçekten "
              "çalışıp çalışmadığının en doğrudan kanıtıdır.",
        "en": "Which classes concentrate as you approach the dock is the most direct "
              "evidence of whether the rule is actually working.",
    },
    "pl_score": {"tr": "Skor", "en": "Score"},
    "pl_rank": {"tr": "Sıra", "en": "Rank"},
    "pl_forecast_picks": {"tr": "Tahmini toplama", "en": "Forecast picks"},
    "pl_urgency_w": {"tr": "Aciliyet ağırlığı", "en": "Urgency weight"},
    "pl_assigned_dist": {"tr": "Atanan mesafe", "en": "Assigned distance"},

    # --- evacuation tab ---
    "ev_h": {
        "tr": "Araç kapıda: ürünü bulup yüklemek",
        "en": "The vehicle is at the door: find it and load it",
    },
    "ev_intro": {
        "tr": "Tahliye üç aşamadır ve her biri ayrı bir kaynakla sınırlıdır: **toplama** "
              "(toplayıcılar), **hazırlama alanında bekleme** (alan kapasitesi), ve "
              "**araca yükleme** (yükleme ekibi ve kalkışa kalan süre).\n\n"
              "Bir sipariş kamyonunu iki farklı sebeple kaçırabilir: ya zamanında "
              "toplanamamıştır, ya da hazır olduğu hâlde ekip ona sıra getirememiştir. "
              "Bu ikisini ayırmak, hangi tarafa kapasite ekleneceğini söyleyen tek sayıdır.",
        "en": "Evacuation is three stages, each limited by a different resource: "
              "**picking** (the pickers), **waiting on the staging lanes** (their "
              "capacity), and **loading onto the vehicle** (the crew, and the time left "
              "before departure).\n\n"
              "An order can miss its truck for two different reasons: it was not picked "
              "in time, or it was ready and the crew never got to it. Separating those is "
              "the single number that says which side needs capacity.",
    },
    "ev_attrib_h": {"tr": "Kaçırılan kamyonlar neyin yüzünden?", "en": "What causes the missed trucks?"},
    "ev_pipeline_h": {"tr": "Sipariş hattı: her aşamada geçen süre", "en": "Order pipeline: time spent at each stage"},
    "ev_truck_h": {"tr": "Araç bazında yükleme", "en": "Loading, truck by truck"},
    "ev_truck_help": {
        "tr": "Her nokta bir araç. Yatay eksen, kalkışa kadar ekibin elindeki sürenin "
              "yüzde kaçını kullandığını gösterir. %100'e dayanan araçlar, hazır malı "
              "geride bırakarak kalkanlardır.",
        "en": "Each point is one vehicle. The horizontal axis is how much of the crew's "
              "available time before departure was actually used. Vehicles pressed "
              "against 100% are the ones that left ready stock behind.",
    },
    "ev_release_h": {"tr": "Dalga bırakma: iki yarıyı birbirine bağlayan kural", "en": "Wave release: the rule that joins the two halves"},
    "ev_release_help": {
        "tr": "Kamyonu henüz uzakta olan sipariş toplamaya açılmaz. Bu kural olmadan "
              "toplayıcılar yarının işini önden toplayıp hazırlama alanını doldurur ve "
              "kapıdaki araca ait işi yapamaz hâle gelir — simülasyon bu kural olmadan "
              "tamamen kilitleniyor.",
        "en": "An order is not released for picking until its truck is close. Without "
              "this rule pickers run ahead on tomorrow's work, fill the staging lanes and "
              "lock themselves out of the work for the vehicle at the door — the "
              "simulation deadlocks outright without it.",
    },
    "ev_staging_dwell": {"tr": "Hazırlama alanında ortalama bekleme", "en": "Mean wait on staging lanes"},
    "ev_window_used": {"tr": "Yükleme penceresi kullanımı", "en": "Loading window used"},
    "ev_orders_per_truck": {"tr": "Araç başına sipariş", "en": "Orders per vehicle"},
    "ev_miss_picking": {"tr": "Toplama kaynaklı", "en": "Caused by picking"},
    "ev_miss_loading": {"tr": "Yükleme kaynaklı", "en": "Caused by loading"},
    "ev_ceiling_h": {"tr": "Bu neyi sınırlıyor?", "en": "What does this cap?"},

    # ---------------- results ----------------
    "rs_h": {"tr": "Gerçekten işe yarıyor mu?", "en": "Does it actually help?"},
    "rs_headline_h": {"tr": "Manşet", "en": "Headline"},
    "rs_missed": {"tr": "Kamyonunu kaçıran sipariş", "en": "Orders missing their truck"},
    "rs_baseline": {"tr": "Taban", "en": "Baseline"},
    "rs_best": {"tr": "En iyi senaryo", "en": "Best scenario"},
    "rs_distance": {"tr": "Satır başına yürüme", "en": "Walking distance per line"},
    "rs_table_h": {"tr": "Senaryo karşılaştırması", "en": "Scenario comparison"},
    "rs_table_help": {
        "tr": "Replikasyonlar üzerinden ortalama. Bileşenler ayrı ayrı da koşuldu, böylece "
              "kazanç iddia edilmek yerine atfedilebiliyor.",
        "en": "Mean over replications. Each component was also run on its own, so the gain "
              "can be attributed rather than asserted.",
    },
    "rs_delta_h": {"tr": "Tabana göre eşleştirilmiş fark", "en": "Paired difference against the baseline"},
    "rs_delta_help": {
        "tr": "Her replikasyon bütün senaryolarda aynı tıkanıklık, toplayıcı becerisi ve "
              "tır gecikmesi gerçekleşmesini gördü. Dolayısıyla farklar eşleştirilmiştir ve "
              "aralık, seviyenin değil farkın yayılımıdır.",
        "en": "Each replication faced identical congestion, picker skill and truck delays "
              "under every scenario, so these differences are paired and the interval is "
              "the spread of the difference, not of the level.",
    },
    "rs_capacity_h": {"tr": "Kapasite: bir depo müdürünün soracağı sayı", "en": "Capacity: the number a warehouse manager asks for"},
    "rs_capacity_help": {
        "tr": "Dikey farkı okursanız bu bir servis seviyesi iyileştirmesi; yatay farkı "
              "okursanız bir kapasite iyileştirmesi. Bütçesi olan çerçeve ikincisidir.",
        "en": "Read the vertical gap and this is a service-level improvement; read the "
              "horizontal gap and it is a capacity one. The second framing is the one with "
              "a budget attached.",
    },
    "rs_models_h": {"tr": "Model karneleri", "en": "Model scorecards"},
    "rs_models_help": {
        "tr": "Her model, yenmesi gereken kuralın yanında raporlanıyor. Tek başına bir hata "
              "metriği, modelin kurulmaya değip değmediği hakkında hiçbir şey söylemez.",
        "en": "Every model is reported next to the rule it has to beat. An error metric on "
              "its own says nothing about whether the model was worth building.",
    },
    "rs_stress_h": {"tr": "Stres testleri", "en": "Stress tests"},
    "rs_stress_help": {
        "tr": "Modeller, tahmin ve raf yerleşimi normal koşullarda eğitildiği gibi kalıyor — "
              "hiçbiri yeniden eğitilmiyor. Sahaya alınmış bir sistemin karşılaştığı durum "
              "da budur.",
        "en": "The models, the forecast and the slot assignment stay exactly as fitted "
              "under normal conditions — nothing is refitted. That is what a deployed "
              "system faces.",
    },
    "orders_per_day": {"tr": "Sipariş / gün", "en": "Orders per day"},
    "on_time_rate": {"tr": "Zamanında sevk oranı", "en": "On-time rate"},
    "rs_phase3_h": {
        "tr": "Faz 3 derinlemesine analizler",
        "en": "Phase 3 deep-dive studies",
    },
    "rs_phase3_help": {
        "tr": "Yükleme ekibi taraması + çapraz eğitim, donmuş çok-haftalık tahmin ile "
              "affinity yerleştirme ve ML-3 kalibrasyon / politika-içi test sonuçları.",
        "en": "Loading crew sweep + cross-training, multi-week frozen forecast + "
              "affinity slotting, and ML-3 calibration / on-policy ablation results.",
    },
    "wi_h": {"tr": "Canlı What-If Simülatörü ve ROI", "en": "Live What-If Simulator & ROI"},
    "wi_intro": {
        "tr": "Kısa bir pencere (5–14 gün) üzerinde kaynak ve politika ayarlarını değiştirip "
              "taban politikayla eşleştirilmiş olarak karşılaştırın, ardından yıllık finansal "
              "etkiyi hesaplayın.",
        "en": "Adjust staffing and policy knobs over a fast 5–14 day evaluation slice "
              "against a paired baseline, then translate service and throughput gains into "
              "annualized financial ROI.",
    },
    "wi_run": {"tr": "Simülasyonu Çalıştır", "en": "Run What-If Simulation"},
    "wi_roi_h": {"tr": "Yıllık Finansal Etki (ROI) Hesaplayıcısı", "en": "Annualized ROI Calculator"},
    "wi_roi_help": {
        "tr": "Hizmet seviyesi (kaçırılan kamyon azalışı), işgücü farkı ve aynı kadroyla "
              "kazanılan eşdeğer kapasitenin yıllık finansal karşılığı.",
        "en": "Annualized value from avoided missed-truck penalties, headcount delta, and "
              "equivalent picker capacity unlocked at constant headcount.",
    },
    "r3d_h": {"tr": "3B Depo Tekrar Oynatıcısı", "en": "3D Warehouse Replay"},
    "r3d_intro": {
        "tr": "Olay günlüğünden üretilen çevrimdışı Three.js-benzeri 3B perspektif "
              "oynatıcı. Orta çapraz koridordaki boşluk yalnızca görsel çizim yardımıdır; "
              "tüm yürüme mesafeleri değiştirilmemiş simülasyon geometrisi üzerinde hesaplanır.",
        "en": "Self-contained offline 3D perspective replay driven purely by the event log. "
              "The middle cross-aisle gap is a visual aid only; all distances are computed "
              "on the unmodified simulation geometry.",
    },
    "r3d_build_live": {"tr": "Canlı 1 Günlük 3B Tekrar Üret", "en": "Generate Live 1-Day 3D Replay"},
    "r3d_download": {"tr": "replay.html İndir", "en": "Download replay.html"},
    "rs_phase5_h": {
        "tr": "Faz 5 operasyonel gerçekçilik ve rotalama analizleri",
        "en": "Phase 5 operational realism & routing studies",
    },
    "rs_phase5_help": {
        "tr": "Or-opt / tıkanıklık farkındalıklı rotalama kıyaslaması, maliyetli kayan "
              "yeniden yerleştirme (re-slotting), planlı dalga salınımı, bölge toplama, "
              "paylaşımlı mal kabul işgücü ve raf ikmali deneyleri.",
        "en": "Or-opt / congestion-aware routing benchmark, costed rolling re-slotting, "
              "planned wave schedules, zone picking, shared putaway labor, and reserve "
              "replenishment studies.",
    },
    "erp_h": {"tr": "Canlı ERP / WMS Veri Yükleme ve Optimizasyon", "en": "Live ERP / WMS Upload & Optimization"},
    "erp_intro": {
        "tr": "ERP/WMS şemasına uygun 7 CSV dosyasını (veya ZIP paketini) yükleyin; sistem "
              "şema doğrulamasını yapar, optimize raf yerleştirme + sevkiyat politikasını "
              "çalıştırır ve yeni görev belgeleri ile 3B dijital ikiz tekrarını üretir.",
        "en": "Upload your 7 ERP/WMS CSV tables (or a ZIP archive); the engine validates the "
              "schema, runs paired baseline vs optimised simulation, and produces downloadable "
              "ERP documents plus an offline 3D replay.",
    },
    "erp_dl_template": {"tr": "Örnek ERP ZIP Şablonunu İndir", "en": "Download Sample ERP Template (ZIP)"},
    "erp_uploader": {
        "tr": "ERP ZIP paketi veya CSV tabloları yükleyin",
        "en": "Upload ERP ZIP archive or CSV tables",
    },
    "erp_mapping_uploader": {
        "tr": "İsteğe bağlı kolon eşleme dosyası (mapping.yaml / .json)",
        "en": "Optional column mapping file (mapping.yaml / .json)",
    },
    "erp_missing": {"tr": "Eksik zorunlu ERP tabloları:", "en": "Missing required ERP tables:"},
    "erp_valid_ok": {"tr": "Şema doğrulaması tamamlandı.", "en": "Schema validation passed."},
    "erp_rejects_h": {"tr": "Reddedilen / filtrelenen satırlar", "en": "Rejected / filtered rows"},
    "erp_run_btn": {"tr": "ERP Akışını Optimize Et", "en": "Optimize Imported ERP Data"},
    "erp_summary_h": {"tr": "Taban vs Optimize Sonuçlar", "en": "Baseline vs Optimised Results"},
    "erp_reloc_metric": {"tr": "Önerilen raf yer değişikliği", "en": "Recommended slot relocations"},
    "erp_dl_export": {"tr": "Optimize ERP Çıktılarını İndir (ZIP)", "en": "Download Optimised ERP Outputs (ZIP)"},
    "erp_replay_h": {"tr": "İçe Aktarılan Verinin 3B Tekrarı", "en": "3D Replay of Imported Operations"},
    "erp_slotting_preview_h": {"tr": "Önerilen yeni raf atamaları (ilk 50)", "en": "Recommended slot assignments (top 50)"},
    "rs_phase6_h": {
        "tr": "Faz 6 darboğaz iyileştirmeleri ve B2C vs B2B kıyaslaması",
        "en": "Phase 6 bottleneck remediation & B2C vs B2B profile study",
    },
    "rs_phase6_help": {
        "tr": "Yük dengeli bölgeleme (load_balanced), proaktif (s, S) raf ikmali ve "
              "küçük sepetli e-ticaret (B2C) ile toptancı (B2B) profillerinin karşılaştırması.",
        "en": "Load-balanced zoning, proactive (s, S) forward-pick replenishment, and "
              "small-basket B2C e-commerce vs B2B wholesale policy comparison.",
    },
    "rs_exec_report_h": {"tr": "Yönetici Raporu İndir", "en": "Export Executive Report"},
    "rs_exec_dl_html": {"tr": "HTML Yönetici Raporu (SVG Grafikli)", "en": "Download Executive HTML Report"},
    "rs_exec_dl_md": {"tr": "Markdown Yönetici Raporu", "en": "Download Executive Markdown Report"},
    "r3d_build_compare": {"tr": "Yan Yana 3B Karşılaştırma Üret", "en": "Generate Side-by-Side 3D Comparison"},
    "r3d_dl_compare": {"tr": "compare_replay.html İndir", "en": "Download compare_replay.html"},
    "cold_start_note": {
        "tr": "Hafif demo modu aktif (önbellekte eğitilmiş LightGBM modeli yok).",
        "en": "Lightweight cold-start mode active (no cached LightGBM bundle found).",
    },
}


def t(key: str, lang: str) -> str:
    """Look up a string; unknown keys surface as themselves rather than crashing."""
    entry = STRINGS.get(key)
    if entry is None:
        return f"[{key}]"
    return entry.get(lang) or entry.get("en") or f"[{key}]"
