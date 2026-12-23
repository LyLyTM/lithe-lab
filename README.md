# lithe-lab

Census exact cho câu hỏi: lưu một LoRA adapter thành dòng chỉ số nguyên
trên một codebook Hadamard xác định thì được gì và mất gì — sai số theo
số chỉ số, đóng gói bit, số adapter thường trú, và khi nào nên giải mã
compiled thay vì giữ dạng chỉ số?

Điểm xuất phát là abstract của Jian Jiang, Oya Celiktutan, Yaohui Wang
và Yutong Ban, *LITHE: Lattice-Indexed Twin Hadamard Encoding for
Diffusion Personalization* (arXiv:2612.36193, nộp 22/12/2026): mỗi
adapter lưu thành dòng chỉ số nguyên trên codebook Hadamard xác định
đóng gói bit; khoảng 10.000 slot adapter dưới 80 GB so với ~150 adapter
rank-16 thường trú trên A100 80 GB chạy FLUX.1-dev; giải mã ấm
4,56 ms/adapter; chế độ index-resident cho mỗi ảnh trong batch một
adapter khác nhau, chế độ decoded compiled trong 1% baseline
LoRA+compile ở 1024² và nhanh 1,07–1,42 lần ở độ phân giải thấp;
3,23 MB/adapter rank-16 trên đĩa, file bf16 đặc lớn hơn 47 lần ở r=16
và 190 lần ở r=64 (khẳng định của tác giả).

Lab này **chỉ đọc abstract**, không tái lập codebook, cách mã hoá hay
thực nghiệm của tác giả. Thay vào đó lab tự định nghĩa mô hình rời rạc
tường minh, tính exact bằng `Fraction`, thư viện chuẩn thuần:

- Một khối adapter là vector hữu tỉ `v ∈ Q^n`; codebook là ma trận
  Hadamard Sylvester `H_n` (phần tử ±1, `HH^T = nI`), hệ số
  `c_i = <v, h_i>/n`, khôi phục `v = Σ c_i h_i` exact.
- Ba cách mã hoá: top-L (giữ L hệ số lớn nhất, lưu chỉ số + hệ số);
  dòng chỉ số bước đơn vị (mỗi chỉ số cộng `s·sign·h_i`, không lưu hệ
  số, greedy theo gain exact, bỏ bước gain bằng 0); và codebook
  "twin" = Hadamard ∪ nguyên tử toạ độ.
- Đóng gói bit dòng chỉ số trên bảng chữ cái cỡ M, số slot thường trú
  theo header/căn chỉnh, ngân sách chỉ số cố định theo rank, và điểm
  giao chi phí phục vụ index-resident/compiled.

## Phát hiện chính (benchmark 8 bảng, ~4,5 giây)

- **Hadamard rẻ cho mẫu đặc, đắt cho mẫu thưa — và bước cố định giết
  hẳn mẫu thưa.** Vector đặc `h1/2` tốn 2 chỉ số ở mọi n; nguyên tử
  toạ độ tốn 8/16/32 chỉ số ở n=4/8/16. Ngược lại spike `e1` có mọi
  hệ số Hadamard bằng `1/n`: với bước `s=1/4` và n≥8, mọi bước đều có
  gain ≤ 0 nên greedy dừng ngay ở 0 chỉ số, sai số = 100% năng lượng.
  Codebook twin (thêm nguyên tử toạ độ) cứu cả hai cực: spike 4 chỉ
  số, dense 2 chỉ số, mẫu trộn `e1/2 + h1/4` 3 chỉ số exact ở mọi n
  (Hadamard thuần: 1 chỉ số nhưng sai số 1/4; toạ độ thuần: 6/10/18).
- **Trên lưới census, Hadamard thắng toạ độ ở L nhỏ nhưng không áp
  đảo.** Census đầy đủ 625 đích `{-1,-1/2,0,1/2,1}^4`: sai số trung
  bình top-1 là 34,60% năng lượng (toạ độ 54,88%), top-2 14,00%
  (23,04%), top-3 5,40% (6,08%). Chỉ 2,72% đích biểu diễn exact bằng
  1 nguyên tử, 18,08% bằng 2. Codebook dấu ngẫu nhiên (seed 7, n=8,
  coherence 0,5 so với 0 của Hadamard) top-1 trên mọi đích dấu: sai
  số 57,08% so với 54,69% của Hadamard — trực giao đáng giá nhưng
  không phải phép màu ở L=1.
- **Bỏ bước hoà tiết kiệm ~36% chỉ số mà không mất gì.** Dòng bước đơn
  vị census n=4, s=1/4: greedy dừng ở gain ≤ 0 tốn trung bình 3,533
  chỉ số, làm tròn hệ số tốn 5,530, sai số trung bình giống hệt
  (0,1248) — hệ số đúng bằng `s/2` tốn một chỉ số mà sai số không
  đổi. Ở s=1/2: 1,626 so với 2,624 chỉ số, cùng sai số 0,3744.
- **Twin exact trên census với giá vừa phải.** s=1/4, n=4: Hadamard
  3,533 chỉ số/sai số 0,1248; toạ độ 9,600 chỉ số/exact; twin 5,504
  chỉ số/exact. Nhưng bảng chữ cái twin lớn hơn (2n nguyên tử có dấu
  so với n) nên mỗi chỉ số đắt bit hơn — so sánh công bằng phải tính
  theo bit, không theo số chỉ số.
- **Đóng gói bit chỉ có lợi khi bảng chữ cái không phải luỹ thừa 2.**
  M=8/16: đóng gói chung tiết kiệm đúng 0. M=24 (ví dụ 3 mức scale ×
  8 nguyên tử): L=1000 tiết kiệm 415/5000 bit (8,3%); M=12 tiết kiệm
  10,4%; M=96 chỉ 5,9%. "Bit packing" trong abstract vì vậy hàm ý
  bảng chữ cái hiệu dụng không phải luỹ thừa 2 (hoặc mã hoá entropy),
  nếu không nó không tiết kiệm gì.
- **Lệch scale là rủi ro chính của bước cố định.** Đích `t·v` với bước
  cố định 1/4: t=1/4 sai số tương đối 64,16% (0,45 chỉ số), t=1/2
  còn 18,72%, t=1 còn 6,24%, t≥2 exact nhưng số chỉ số tăng tuyến
  tính theo t (9,06 ở t=2; 18,12 ở t=4). Adapter nhỏ hơn scale thiết
  kế bị xoá gần hết; scale theo adapter (header) là bắt buộc, không
  phải tuỳ chọn.
- **Số liệu abstract hàm ý kích thước file chỉ số gần như không đổi
  theo rank.** File đặc lớn hơn 47 lần (r=16) và 190 lần (r=64), mà
  file đặc tỉ lệ với r, nên file chỉ số r=64/r=16 ≈ 4·47/190 = 94/95
  ≈ 0,989. Ngân sách chỉ số cố định nghĩa là sai số phải tăng theo
  rank: với đường cong sai số census, ngân sách 64 chỉ số cho sai số
  hàng trung bình 0% ở 16 hàng nhưng 34,60% năng lượng ở 64 hàng;
  ngân sách 16 ở 64 hàng: 83,65%. Nén theo rank là đánh đổi
  sai số–rank, không phải nén miễn phí.
- **Slot thường trú nhạy với header và căn chỉnh hơn payload.**
  10.000 slot trong 80 GB hàm ý ≤ 8 MB thường trú mỗi slot, trong khi
  10.000 × 3,23 MB trên đĩa chỉ là 32,3 GB. Payload 3,23 MB + header
  4 MB còn 11.065 slot/80 GB; căn chỉnh slot lên 8 MB cho đúng
  10.000 slot, lên 16 MB còn 5.000. Con số slot vì vậy nói về chi phí
  thường trú mỗi slot (metadata, căn chỉnh, bộ nhớ đệm giải mã) nhiều
  hơn về kích thước file.
- **Compiled chỉ thắng khi adapter được tái dùng đủ nhiều.** Giải mã
  một lần 4,56 ms, compiled tiết kiệm Δ ms/ảnh so với index-resident:
  thắng khi số ảnh dùng chung adapter k > 4,56/Δ — Δ=5 ms thì k>0,912
  (luôn thắng), Δ=1 ms thì k>4,56, Δ=0,1 ms thì k>45,6, Δ=0,01 ms
  (mức "trong 1%" ở độ phân giải cao) thì k>456. Batch mỗi ảnh một
  adapter (k=1) là vùng của index-resident trừ khi Δ lớn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 -m benchmarks.bench             # 8 bảng, ~4,5 giây
```

## Giới hạn

Chỉ đọc abstract; codebook/cách mã hoá thật của LITHE (lattice, twin
Hadamard, mức scale) không được tái lập — mô hình ở đây tự định nghĩa
và ghi rõ. Đích census là lưới hữu tỉ nhỏ, không phải adapter thật;
sai số Frobenius không đo chất lượng ảnh. Số liệu 47×/190×/10.000 slot
là khẳng định của tác giả, lab chỉ suy ra hệ quả số học từ chúng.

## English summary

Exact rational census of Hadamard index-stream adapter encoding,
prompted by the LITHE abstract (arXiv:2612.36193; abstract only, no
reproduction). Dense sign patterns cost 2 indices at any n, but a
coordinate spike has all Hadamard coefficients equal to 1/n and a
fixed step of 1/4 encodes it as nothing at n≥8 (100% error); a twin
Hadamard+coordinate codebook fixes both extremes. Skipping zero-gain
tie steps saves ~36% of indices at identical census error. Bit
packing saves exactly nothing for power-of-two alphabets (8.3% at
alphabet 24, L=1000). Fixed-step encoding collapses under scale
mismatch (64% relative error at t=1/4). The abstract's 47x/190x dense
ratios imply a rank-independent index file (ratio 94/95), so error
must grow with rank under a fixed index budget. Resident slots are
dominated by per-slot overhead/alignment, and compiled decoding only
wins when an adapter is reused k > 4.56/Δ times.

## License

MIT
