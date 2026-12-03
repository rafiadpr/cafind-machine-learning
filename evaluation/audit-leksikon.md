# Audit leksikon ABSA Cafind

Leksikon aspek dan polaritas berasal dari aturan proyek, dengan riwayat awal pada revisi c3a84a3 dan 075caff. Kode awal tidak mencatat nama kamus eksternal atau asal setiap entri. Berkas absa_lexicon.json sekarang menyimpan aspek, polaritas, normalisasi informal, nomina berakhiran -nya, negasi, dan penguat atau pelemah dalam kelompok terpisah.

Pemeriksaan kosakata memakai 7.964 dari 8.010 baris reviews.csv. Sebanyak 46 baris dikeluarkan karena ID-nya termasuk 39 ulasan uji F.4 atau karena teksnya sama setelah huruf kecil dan perataan spasi. Jumlah pada tabel menghitung ulasan yang menyebut bentuk tersebut, satu kali per ulasan.

| Bentuk | Jumlah di korpus pengembangan | Bentuk yang dibaca | Makna dan aspek | Polaritas atau bobot |
|---|---:|---|---|---|
| murce, murmer | 14, 12 | murah | Harga terjangkau, seperti “harganya murce” | Positif, 1,0 + 1,5 pada harga |
| affordable | 89 | terjangkau | Harga, seperti “Cozy and affordable” | Positif, 1,0 + 1,5 pada harga |
| josjis, mantul, muantap | 27, 9, 3 | Bentuk asli | Pujian untuk aspek yang disebut, seperti “Makanan dan minumannya josjis” | Positif, 1,0 |
| lemot | 28 | lemot | Lambat, misalnya pada fasilitas Wi-Fi. Entri lama dipertahankan | Negatif, 1,2 |
| worth it, worthit | 126, 3 | worth it | Sepadan dengan biaya, seperti “harga worth it bgt” | Positif, 1,0 sebelum penguat |
| wenak, uwenak, uenak | 14, 2, 2 | enak | Rasa, seperti “Kopi e uenak bgt” | Positif, 1,0 sebelum penguat |
| ngebut | 2 | kencang | Kecepatan, seperti “Wifi banyak & ngebut” | Positif, 1,0 + 1,5 pada fasilitas |
| dikit | 36 | sedikit | Jumlah kecil, misalnya ketersediaan colokan | Negatif, 1,2 + 1,5 pada fasilitas |
| ngak, enggak | 3, 9 | Bentuk asli | Penanda negasi | Membalik polaritas dalam lingkup |
| poll | 59 | poll | Penguat seperti “pol” | Pengali 1,4 |
| nyamann | 30 | nyaman | Kenyamanan, aspek suasana | Positif, 1,0 |
| harganya, makanannya, colokannya | 174, 435, 15 | harga, makanan, colokan | Nomina yang membantu mendeteksi aspek | Polaritas mengikuti penilaian dalam klausa |

Bobot sangat, banget, dan terlalu adalah 1,4. Bobot agak 0,7 dan cukup 0,85. Pada frasa tidak terlalu, pengali 0,65 melemahkan penilaian setelah negasi. Aturan memberi bobot dasar 1,1 saat kata negatif dibalik menjadi penilaian positif. Angka tersebut merupakan bobot heuristik.

Ungkapan “kantong jebol” sudah ada sebagai penanda harga. Korpus pengembangan tidak memuatnya sehingga evaluasi memakai contoh buatan. Sarkasme seperti “Wi-Fi cepat sekali sampai satu pesan butuh sejam” masih terbaca positif.

Kamus SLANG_MAP di scripts/preprocess.py dipakai untuk ekspor text_clean. ABSA aplikasi memakai leksikon sendiri dan menjaga kutipan asli. Contoh “harga worth it bgt” menjadi “harga worth it banget” pada ekspor. ABSA membaca worth it sebagai satu token dan bgt sebagai penguat tanpa mengubah kutipan. Sastrawi 1.0.1 diuji pada salinan masukan evaluasi di compare_alternatives.py. Pipeline aktif memakai kamus normalisasi dan aturan akhiran terbatas.
