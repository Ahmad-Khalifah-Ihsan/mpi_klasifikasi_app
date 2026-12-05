#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define K 5
#define MAX_DATA 50000

// Struktur data untuk menyimpan 4 fitur karakteristik film dan 1 label kelas rating
typedef struct {
    double f[4]; // [0]: Popularity, [1]: Vote Count, [2]: Bahasa (EN), [3]: Panjang Sinopsis
    int label;   // 0: Rendah (< 6.5), 1: Sedang (6.5 - 7.4), 2: Tinggi (>= 7.5)
} Movie;

// Menghitung kuadrat jarak Euclidean (Squared Euclidean Distance) antara 2 film
double sq_dist(Movie a, Movie b) {
    double dist = 0.0;
    for (int i = 0; i < 4; i++) {
        double diff = a.f[i] - b.f[i];
        dist += diff * diff;
    }
    return dist;
}

// Algoritma K-Nearest Neighbors (KNN) untuk memprediksi kelas rating film uji
int predict_knn(Movie *train, int n_train, Movie test) {
    double best_dist[K];
    int best_label[K];

    for (int i = 0; i < K; i++) {
        best_dist[i] = 1e18;
        best_label[i] = 0;
    }

    // Mencari K tetangga terdekat dari data latih
    for (int i = 0; i < n_train; i++) {
        double d = sq_dist(train[i], test);
        if (d < best_dist[K - 1]) {
            int j = K - 1;
            while (j > 0 && d < best_dist[j - 1]) {
                best_dist[j] = best_dist[j - 1];
                best_label[j] = best_label[j - 1];
                j--;
            }
            best_dist[j] = d;
            best_label[j] = train[i].label;
        }
    }

    // Voting mayoritas kelas dari K tetangga terdekat
    int votes[3] = {0, 0, 0};
    for (int i = 0; i < K; i++) {
        if (best_label[i] >= 0 && best_label[i] <= 2) {
            votes[best_label[i]]++;
        }
    }

    int pred = 0;
    if (votes[1] > votes[0]) pred = 1;
    if (votes[2] > votes[pred]) pred = 2;

    return pred;
}

int main(int argc, char **argv) {
    int rank, size, name_len;
    char processor_name[MPI_MAX_PROCESSOR_NAME];

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Get_processor_name(processor_name, &name_len);

    int n_train = 0, n_test = 0;
    Movie *train_data = NULL;
    Movie *test_data = NULL;

    // 1. MASTER (Rank 0) membaca file train_data.txt dan test_data.txt
    if (rank == 0) {
        FILE *f_train = fopen("train_data.txt", "r");
        FILE *f_test  = fopen("test_data.txt", "r");

        if (!f_train || !f_test) {
            printf("Error: File train_data.txt / test_data.txt tidak ditemukan!\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        train_data = (Movie *)malloc(MAX_DATA * sizeof(Movie));
        test_data  = (Movie *)malloc(MAX_DATA * sizeof(Movie));

        while (n_train < MAX_DATA &&
               fscanf(f_train, "%lf %lf %lf %lf %d",
                      &train_data[n_train].f[0], &train_data[n_train].f[1],
                      &train_data[n_train].f[2], &train_data[n_train].f[3],
                      &train_data[n_train].label) == 5) {
            n_train++;
        }
        fclose(f_train);

        while (n_test < MAX_DATA &&
               fscanf(f_test, "%lf %lf %lf %lf %d",
                      &test_data[n_test].f[0], &test_data[n_test].f[1],
                      &test_data[n_test].f[2], &test_data[n_test].f[3],
                      &test_data[n_test].label) == 5) {
            n_test++;
        }
        fclose(f_test);

        // Menyesuaikan jumlah data uji agar habis dibagi dengan jumlah node
        n_test -= (n_test % size);

        printf("\n[MASTER] Klasifikasi Rating Film Paralel (Open MPI - KNN, K=%d)\n", K);
        printf("[MASTER] Data Latih: %d film | Data Uji: %d film (%d film/node)\n\n",
               n_train, n_test, n_test / size);
    }

    // 2. Sinkronisasi dan mulai pencatatan waktu global
    MPI_Barrier(MPI_COMM_WORLD);
    double total_start = MPI_Wtime();

    // 3. Broadcast jumlah data latih dan data uji ke seluruh node
    MPI_Bcast(&n_train, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_test, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        train_data = (Movie *)malloc(n_train * sizeof(Movie));
    }

    // 4. Broadcast seluruh data latih ke semua node worker
    MPI_Bcast(train_data, n_train * sizeof(Movie), MPI_BYTE, 0, MPI_COMM_WORLD);

    // 5. Scatter (bagi rata) data uji ke masing-masing node
    int local_n = n_test / size;
    Movie *local_test = (Movie *)malloc(local_n * sizeof(Movie));

    MPI_Scatter(test_data, local_n * sizeof(Movie), MPI_BYTE,
                local_test, local_n * sizeof(Movie), MPI_BYTE,
                0, MPI_COMM_WORLD);

    // 6. Proses klasifikasi KNN secara paralel di masing-masing node
    double local_start = MPI_Wtime();
    int local_correct = 0;
    int local_class_pred[3] = {0, 0, 0};
    int local_conf_matrix[3][3] = {{0}};

    for (int i = 0; i < local_n; i++) {
        int actual = local_test[i].label;
        if (actual >= 0 && actual <= 2) {
            int pred = predict_knn(train_data, n_train, local_test[i]);
            if (pred == actual) {
                local_correct++;
            }
            local_class_pred[pred]++;
            local_conf_matrix[actual][pred]++;
        }
    }

    double local_time_ms = (MPI_Wtime() - local_start) * 1000.0;
    double local_acc = (local_n > 0) ? ((double)local_correct / local_n) * 100.0 : 0.0;

    int start_idx = rank * local_n + 1;
    int end_idx   = (rank + 1) * local_n;

    printf("-> [Node: %-7s | Rank: %d | PID: %d] Uji %4d-%4d (%d film) | Benar: %d (%.2f%%) | %.2f ms\n",
           processor_name, rank, getpid(), start_idx, end_idx, local_n, local_correct, local_acc, local_time_ms);

    // 7. Reduce (mengumpulkan & menjumlahkan hasil dari seluruh node ke Master)
    int global_correct = 0;
    int global_class_pred[3] = {0, 0, 0};
    int global_conf_matrix[3][3] = {{0}};

    MPI_Reduce(&local_correct, &global_correct, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_class_pred, global_class_pred, 3, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_conf_matrix, global_conf_matrix, 9, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double total_end = MPI_Wtime();

    // 8. MASTER menampilkan hasil akhir klasifikasi dan Confusion Matrix
    if (rank == 0) {
        double total_time_ms = (total_end - total_start) * 1000.0;
        double global_acc = (n_test > 0) ? ((double)global_correct / n_test) * 100.0 : 0.0;

        printf("\n========================================================================\n");
        printf("HASIL KLASIFIKASI RATING FILM PARALEL (%d NODE - OPEN MPI)\n", size);
        printf("========================================================================\n");
        printf("Metode               : K-Nearest Neighbors (KNN, K = %d)\n", K);
        printf("Fitur Karakteristik  : Popularity, Vote Count, Bahasa (EN), Panjang Sinopsis\n");
        printf("Total Data Uji       : %d film | Prediksi Benar: %d film\n", n_test, global_correct);
        printf("Akurasi Global       : %.2f%% | Total Waktu Eksekusi: %.2f ms\n", global_acc, total_time_ms);
        printf("------------------------------------------------------------------------\n");
        printf("Hasil Prediksi per Kelas Rating:\n");
        printf("  Kelas 0 (Rendah < 6.5)     : %d film\n", global_class_pred[0]);
        printf("  Kelas 1 (Sedang 6.5 - 7.4) : %d film\n", global_class_pred[1]);
        printf("  Kelas 2 (Tinggi >= 7.5)    : %d film\n", global_class_pred[2]);
        printf("------------------------------------------------------------------------\n");
        printf("Confusion Matrix (Baris = Aktual, Kolom = Prediksi):\n");
        printf("                  Pred Rendah   Pred Sedang   Pred Tinggi\n");
        printf("  Aktual Rendah : %11d   %11d   %11d\n",
               global_conf_matrix[0][0], global_conf_matrix[0][1], global_conf_matrix[0][2]);
        printf("  Aktual Sedang : %11d   %11d   %11d\n",
               global_conf_matrix[1][0], global_conf_matrix[1][1], global_conf_matrix[1][2]);
        printf("  Aktual Tinggi : %11d   %11d   %11d\n",
               global_conf_matrix[2][0], global_conf_matrix[2][1], global_conf_matrix[2][2]);
        printf("========================================================================\n");
    }

    free(train_data);
    free(local_test);
    if (rank == 0) {
        free(test_data);
    }

    MPI_Finalize();
    return 0;
}

