

Repository ini dibuat untuk memenuhi tugas praktikum mata kuliah Kecerdasan Buatan (KB) Pertemuan 8.

**Identitas:**
- **Nama:** Hafizh Naufal Raditya
- **NIM:** H1D024061


---

## Deskripsi Tugas
Implementasi  model *Convolutional Neural Network* (CNN) menggunakan framework TensorFlow dan Keras. Tujuannya adalah membuat AI yang bisa mengenali dan mengklasifikasikan gambar bentuk jari tangan (Gunting, Batu, Kertas).

Model ini dilatih menggunakan dataset gambar berwarna beresolusi 150x150, melewati beberapa *Convolutional layer* dan *MaxPooling layer* untuk mengekstrak fitur visualnya secara otomatis sebelum masuk ke tahap klasifikasi akhir.

## Cara Menjalankan Program

### 1. Install Library
Pastikan Python sudah terinstal di laptop, kemudian install library yang dibutuhkan dengan menjalankan perintah ini di terminal:
```bash
pip install tensorflow pandas numpy
