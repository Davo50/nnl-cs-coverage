// Лабораторная работа 2. Схема NNL Complete Subtrees.
//
// Пункт 1: статистическая оценка среднего размера покрытия при n = 1000
// и r ∈ {0.1n, 0.2n, ..., 0.9n} отозванных, выборка N = 1 000 000.
// Пункт 2: точная теоретическая формула для E[|cover|].
//
// Модель дерева: n = 1000 абонентов, но NNL работает с полным двоичным
// деревом, поэтому берём 2^10 = 1024 листа. Последние 24 листа — "пустые",
// всегда считаются отозванными.
//
// Запуск:
//     go run nnl_cs.go
// или с указанием числа ядер:
//     GOMAXPROCS=8 go run nnl_cs.go
package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"os"
	"runtime"
	"strconv"
	"sync"
	"time"
)

// ---------------------------------------------------------------------------
// Пункт 1: симуляция
// ---------------------------------------------------------------------------

// simulateBatch моделирует batchSize независимых выборок и возвращает сумму
// и сумму квадратов размеров покрытия. Отдельная функция на батч — чтобы
// можно было запускать параллельно в нескольких горутинах.
//
// Параметры:
//   nUsers    — число реальных абонентов (1000)
//   nLeaves   — число листьев в дереве (1024, степень двойки)
//   rRevoked  — число отозванных среди реальных
//   batchSize — сколько симуляций выполнить
//   rng       — независимый ГСЧ для этой горутины
func simulateBatch(nUsers, nLeaves, rRevoked, batchSize int, rng *rand.Rand) (sum, sumSq int64) {
	depth := 0
	for (1 << depth) < nLeaves {
		depth++
	}

	// Буфер под флаги steiner для одного дерева. Чётный размер —
	// чтобы indexing был проще; на уровне листьев длина = nLeaves,
	// дальше уполовинивается.
	level := make([]uint8, nLeaves)

	// Для выбора r случайных индексов без повторений используем частичное
	// перемешивание Фишера–Йейтса: нужно всего r свопов.
	perm := make([]int, nUsers)
	for i := range perm {
		perm[i] = i
	}

	for s := 0; s < batchSize; s++ {
		// Сбрасываем флаги.
		for i := 0; i < nLeaves; i++ {
			level[i] = 0
		}
		// Пустые листья отозваны всегда.
		for i := nUsers; i < nLeaves; i++ {
			level[i] = 1
		}
		// Частичный Фишер–Йейтс: первые r позиций perm — случайная выборка
		// размера r из {0,...,nUsers-1} без повторений.
		for i := 0; i < rRevoked; i++ {
			j := i + rng.IntN(nUsers-i)
			perm[i], perm[j] = perm[j], perm[i]
			level[perm[i]] = 1
		}

		// Считаем покрытие снизу вверх. На каждом шаге соседние пары
		// сливаются: родитель steiner ⇔ хоть один ребёнок steiner.
		// Ребёнок попадает в покрытие, если он НЕ steiner, а родитель steiner.
		var cover int64
		size := nLeaves
		for size > 1 {
			half := size / 2
			for i := 0; i < half; i++ {
				l := level[2*i]
				r := level[2*i+1]
				parent := l | r
				if parent == 1 {
					if l == 0 {
						cover++
					}
					if r == 0 {
						cover++
					}
				}
				level[i] = parent
			}
			size = half
		}
		// Особый случай: если корень не steiner, покрытие = {корень}.
		// (При наших 24 пустых листьях невозможно, но оставляем для общности.)
		if level[0] == 0 {
			cover++
		}

		sum += cover
		sumSq += cover * cover
	}
	return sum, sumSq
}

// simulateParallel раскидывает nSamples симуляций по numWorkers горутинам
// и возвращает выборочное среднее и несмещённое СКО.
func simulateParallel(nUsers, nLeaves, rRevoked, nSamples, numWorkers int, seed uint64) (mean, sd float64) {
	// Делим работу как можно ровнее.
	perWorker := nSamples / numWorkers
	remainder := nSamples % numWorkers

	var wg sync.WaitGroup
	sums := make([]int64, numWorkers)
	sumSqs := make([]int64, numWorkers)

	for w := 0; w < numWorkers; w++ {
		bs := perWorker
		if w < remainder {
			bs++
		}
		if bs == 0 {
			continue
		}
		wg.Add(1)
		go func(workerID, batchSize int) {
			defer wg.Done()
			// Независимый ГСЧ на воркер — ПЧП-стрим с разными seed'ами.
			rng := rand.New(rand.NewPCG(seed, uint64(workerID)+1))
			s, sq := simulateBatch(nUsers, nLeaves, rRevoked, batchSize, rng)
			sums[workerID] = s
			sumSqs[workerID] = sq
		}(w, bs)
	}
	wg.Wait()

	var totalSum, totalSumSq int64
	for i := 0; i < numWorkers; i++ {
		totalSum += sums[i]
		totalSumSq += sumSqs[i]
	}

	n := float64(nSamples)
	mean = float64(totalSum) / n
	// Несмещённая оценка дисперсии: (Σx² − n·mean²) / (n − 1).
	variance := (float64(totalSumSq) - n*mean*mean) / (n - 1)
	if variance < 0 {
		variance = 0 // защита от накопленной ошибки округления
	}
	sd = math.Sqrt(variance)
	return mean, sd
}

// ---------------------------------------------------------------------------
// Пункт 2: теоретическая оценка
// ---------------------------------------------------------------------------

// theoreticalMean вычисляет точное E[|cover|] через big.Rat, чтобы
// избежать потери точности при делении больших биномиальных коэффициентов.
//
// Формула. Узел v называем steiner, если в его поддереве есть отозванный
// реальный лист ИЛИ хотя бы один пустой лист. Обозначим a_v — число
// реальных листьев в поддереве узла v, L_d = 2^(depth-d) — число листьев
// в поддереве узла уровня d. Тогда
//
//	P(v не steiner) = C(n - a_v, r) / C(n, r),  если a_v == L_d;
//	                  0,                         иначе.
//
// Узел v входит в покрытие ⇔ v не steiner, а родитель steiner, поэтому
//
//	P(v в покрытии) = P(v не steiner) − P(parent(v) не steiner).
//
// Для корня добавляем P(корень не steiner) отдельным слагаемым.
func theoreticalMean(nUsers, nLeaves, rRevoked int) float64 {
	depth := 0
	for (1 << depth) < nLeaves {
		depth++
	}

	// a[d][i] — число реальных листьев в поддереве i-го узла уровня d.
	// Начинаем с листьев и поднимаемся.
	levels := make([][]int, depth+1)
	levels[depth] = make([]int, nLeaves)
	for i := 0; i < nUsers; i++ {
		levels[depth][i] = 1
	}
	for d := depth - 1; d >= 0; d-- {
		cnt := 1 << d
		levels[d] = make([]int, cnt)
		child := levels[d+1]
		for i := 0; i < cnt; i++ {
			levels[d][i] = child[2*i] + child[2*i+1]
		}
	}

	totalC := binom(nUsers, rRevoked)
	if totalC.Sign() == 0 {
		return 0.0
	}

	// P(v не steiner) для всех узлов уровня d, суммированное.
	// Возвращаем big.Rat — сумму вероятностей. Кэшируем C(n-a, r)
	// по значениям a, чтобы не пересчитывать биномы.
	cache := make(map[int]*big.Int)
	getBinom := func(a int) *big.Int {
		if v, ok := cache[a]; ok {
			return v
		}
		v := binom(nUsers-a, rRevoked)
		cache[a] = v
		return v
	}

	sumPNotSteiner := func(d int) *big.Rat {
		L := 1 << (depth - d)
		total := new(big.Int)
		for _, a := range levels[d] {
			if a == L {
				total.Add(total, getBinom(a))
			}
		}
		return new(big.Rat).SetFrac(total, totalC)
	}

	// E[|cover|] = P(корень не steiner) + Σ_{d=1..depth} (S_d − 2·S_{d-1}),
	// где S_d — сумма P(v не steiner) по узлам уровня d.
	expected := new(big.Rat)
	expected.Add(expected, sumPNotSteiner(0)) // вклад корня

	two := big.NewRat(2, 1)
	prevSum := sumPNotSteiner(0)
	for d := 1; d <= depth; d++ {
		currSum := sumPNotSteiner(d)
		delta := new(big.Rat).Sub(currSum, new(big.Rat).Mul(two, prevSum))
		expected.Add(expected, delta)
		prevSum = currSum
	}

	f, _ := expected.Float64()
	return f
}

// binom возвращает C(n, k) как big.Int. Значение 0 при k < 0 или k > n.
func binom(n, k int) *big.Int {
	if k < 0 || k > n {
		return new(big.Int)
	}
	if k > n-k {
		k = n - k
	}
	res := big.NewInt(1)
	num := new(big.Int)
	den := new(big.Int)
	for i := 0; i < k; i++ {
		num.SetInt64(int64(n - i))
		den.SetInt64(int64(i + 1))
		res.Mul(res, num)
		res.Quo(res, den)
	}
	return res
}

// ---------------------------------------------------------------------------
// Запуск
// ---------------------------------------------------------------------------

type row struct {
	frac     float64
	r        int
	empMean  float64
	empSD    float64
	empSE    float64
	theory   float64
	elapsedS float64
}

func main() {
	const (
		nUsers    = 1000
		nLeaves   = 1024 // 2^10
		nSamples  = 1_000_000
		seed      = uint64(42)
	)
	fractions := []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
	numWorkers := runtime.NumCPU()

	fmt.Printf("workers: %d, nSamples per r: %d\n\n", numWorkers, nSamples)
	fmt.Printf("%5s %5s %12s %10s %12s %10s %8s\n",
		"r/n", "r", "emp_mean", "emp_sd", "theory", "|emp-th|", "time,s")
	fmt.Println("------------------------------------------------------------------------")

	var rows []row
	totalStart := time.Now()

	for _, frac := range fractions {
		r := int(math.Round(frac * nUsers))

		start := time.Now()
		mean, sd := simulateParallel(nUsers, nLeaves, r, nSamples, numWorkers, seed+uint64(r))
		elapsed := time.Since(start).Seconds()

		theory := theoreticalMean(nUsers, nLeaves, r)
		se := sd / math.Sqrt(float64(nSamples))

		fmt.Printf("%5.1f %5d %12.4f %10.4f %12.4f %10.4f %8.2f\n",
			frac, r, mean, sd, theory, math.Abs(mean-theory), elapsed)

		rows = append(rows, row{
			frac: frac, r: r,
			empMean: mean, empSD: sd, empSE: se,
			theory: theory, elapsedS: elapsed,
		})
	}

	fmt.Printf("\ntotal time: %.2f s\n", time.Since(totalStart).Seconds())

	// Сохраняем CSV рядом с исполняемым файлом.
	f, err := os.Create("results.csv")
	if err != nil {
		fmt.Fprintf(os.Stderr, "could not create csv: %v\n", err)
		return
	}
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()

	_ = w.Write([]string{"frac", "r", "emp_mean", "emp_sd", "emp_se", "theory"})
	for _, r := range rows {
		_ = w.Write([]string{
			strconv.FormatFloat(r.frac, 'f', 1, 64),
			strconv.Itoa(r.r),
			strconv.FormatFloat(r.empMean, 'f', 6, 64),
			strconv.FormatFloat(r.empSD, 'f', 6, 64),
			strconv.FormatFloat(r.empSE, 'f', 6, 64),
			strconv.FormatFloat(r.theory, 'f', 6, 64),
		})
	}
	fmt.Println("saved: results.csv")
}
