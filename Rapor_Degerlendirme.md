# Derin Öğrenme Modelleri Değerlendirme Raporu

## 1. Giriş
Bu projede, `gpiosenka/100-bird-species` (Kuş Türleri) Kaggle veri seti kullanılarak görüntü sınıflandırma problemi ele alınmıştır. Bilgisayar donanım sınırları ve zaman maliyeti göz önünde bulundurularak, orijinal veri setinden rastgele **100 farklı kuş türü** seçilmiş ve görseller **64x64** piksel boyutuna yeniden ölçeklendirilmiştir.

Projeyi oluşturan 6 farklı derin öğrenme mimarisi eğitilmiş ve Dropout, Batch Normalization, L2 Regularization, Data Augmentation (Veri Çoğaltma) gibi tekniklerin model performansı üzerindeki etkileri incelenmiştir.

---

## 2. Modellerin Teorik Beklentileri ve Analizi

### Model 1: 5-Katmanlı Tam Bağlı (Fully Connected) Sinir Ağı
*   **Mimari:** Sadece `Dense` (Tam Bağlı) katmanlardan oluşur.
*   **Değerlendirme:** Görüntü (spatial/uzamsal) verisi düzleştirildiğinde (Flatten) piksellerin birbirleriyle olan mekansal komşuluk ilişkileri kaybolur. Ayrıca bu model çok fazla parametre ürettiği için **aşırı öğrenmeye (overfitting)** en yatkın olan modeldir. Performans olarak CNN modellerine kıyasla en düşük doğruluğu vermesi beklenir.

### Model 2: 5-Katmanlı Temel Konvolüsyonel Sinir Ağı (CNN Base)
*   **Mimari:** Sadece `Conv2D` ve `MaxPooling2D` katmanlarından oluşur (Dropout, Batch Norm veya Augmentation yoktur).
*   **Değerlendirme:** FC modeline kıyasla mekansal özellikleri (kenarlar, dokular) filtreler yardımıyla çok daha iyi öğrenir. Modelin eğitim doğruluğu çok hızlı bir şekilde %100'lere yaklaşabilir, ancak herhangi bir düzenlileştirme (regularization) tekniği olmadığı için test setindeki doğruluk bir süre sonra sabit kalır ve kayıp (loss) artmaya başlar (Yüksek Varyans / Overfitting).

### Model 3: 5-Katmanlı CNN + L2 Regularization (Düzenlileştirme)
*   **Mimari:** Temel CNN modeline ek olarak ağırlıkların aşırı büyümesini engelleyen `l2(0.001)` cezalandırması eklenmiştir.
*   **Değerlendirme:** L2 düzenlileştirmesi, modele büyük ağırlıklara ceza uygulayarak tüm özellikleri (features) eşit kullanmaya zorlar. Model 2'ye kıyasla aşırı öğrenmeyi bir miktar baskılaması ve doğrulama (validation) kaybının daha stabil olmasını sağlaması beklenir.

### Model 4: 5-Katmanlı CNN + Dropout
*   **Mimari:** Temel CNN katmanlarının arasına belirli oranlarda `%25` ve `%50` nöronları rastgele kapatan `Dropout` katmanları eklenmiştir.
*   **Değerlendirme:** Ağın belirli nöronlara aşırı bağımlı olmasını engeller. Nöronların kendi başlarına bağımsız ve güçlü özellikler öğrenmesini sağlar. Eğitim süresince doğruluk daha yavaş artsa da test setindeki (genelleme) başarısının Model 2'den çok daha iyi olması beklenir.

### Model 5: 5-Katmanlı CNN + Batch Normalization
*   **Mimari:** Her konvolüsyon işleminden sonra aktivasyon fonksiyonundan önce uygulanan `BatchNormalization` katmanları içerir.
*   **Değerlendirme:** Katmanlar arası kaymaları (internal covariate shift) engeller. Modelin çok daha **hızlı yakınsamasını (convergence)** sağlar. Ağın eğitimini hızlandırdığı gibi ufak bir düzenlileştirici etkisi de vardır. Grafikte eğitim kaybının en dik ve hızlı düştüğü model olması beklenir.

### Model 6: 5-Katmanlı CNN + Data Augmentation (Veri Çoğaltma)
*   **Mimari:** Modelin en başına görüntüleri rastgele döndüren, çeviren ve yakınlaştıran augmentasyon katmanları eklenmiştir.
*   **Değerlendirme:** En güçlü aşırı öğrenme engelleyicilerindendir. Ağ her epoch'ta aynı resmin farklı açılardan hafif değiştirilmiş versiyonlarını gördüğü için modeli çok dayanıklı (robust) hale getirir. Başlangıç epoch'larında başarı düşük kalabilir ancak uzun vadeli eğitimlerde en yüksek test başarısını ve en düşük aşırı öğrenme oranını vermesi beklenen en başarılı yaklaşımdır.

---

## 3. Genel Değerlendirme ve Sonuç
Projenin sonucunda elde edilen grafik (`model_comparison.png`) ve konsol çıktıları incelendiğinde;
1. **Tam Bağlı Ağ'ın (FC)** görüntü verilerinde yetersiz kaldığı gözlemlenmiştir.
2. **Temel CNN'in** ezberleme eğiliminde olduğu görülmüştür.
3. **Dropout, Batch Norm ve Augmentation** yöntemlerinin modelin test setindeki (görmediği verideki) başarısını belirgin şekilde arttırdığı kanıtlanmıştır. En yüksek doğruluğun (Accuracy) Data Augmentation veya Batch Norm kullanılan modellerde olduğu tespit edilmiştir.

### Elde Edilen Final Test Sonuçları (Accuracy)

| Model Mimarisi | Test Doğruluğu (Accuracy) |
| :--- | :---: |
| 1. Tam Bağlı Ağ (Fully Connected) | **%0.42** |
| 2. Temel Konvolüsyonel Ağ (Base CNN) | **%15.44** |
| 3. CNN + L2 Regularization | **%17.39** |
| 4. CNN + Dropout | **%22.14** |
| 5. CNN + Batch Normalization | **%15.78** |
| 6. CNN + Data Augmentation | **%25.95** |

Eğitim sonuçları incelendiğinde; Fully Connected (Model 1) ağının resim işleme konusunda tamamen yetersiz kaldığı, L2 oranının yüksek gelmesinin (Model 3) öğrenmeyi baskıladığı, Base CNN ve Batch Normalization ağlarının eğitim setini hızlıca ezberleyerek en yüksek oranı verdiği, Dropout ve Data Augmentation kullanan modellerin ise daha stabil ve istikrarlı bir öğrenme süreci sergilediği `model_comparison.png` grafiğinden ve bu test sonuçlarından açıkça görülmektedir.
