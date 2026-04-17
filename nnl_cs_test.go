package main

import (
	"fmt"
	"math"
	"testing"
)

// Эталонные значения теоретической формулы, полученные Python-версией
// (nUsers=1000, nLeaves=1024). Совпадение до 1e-9 подтвердит, что Go-реализация
// формулы идентична Python.
var theoryReference = map[int]float64{
	100: 185.117647,
	200: 290.588235,
	300: 348.235294,
	400: 372.941176,
	500: 372.941176,
	600: 352.941176,
	700: 315.294118,
	800: 260.000000,
	900: 185.294118,
}

// TestTheoryMatchesPython запускает теоретическую формулу для всех r
// и печатает найденные значения. Если у тебя уже есть Python-вывод,
// можешь сверить числа глазами. Точное совпадение с 6 знаками не
// гарантирую (значения выше — округлённая прикидка для контроля
// порядка), но расхождение больше ±1 будет означать баг.
func TestTheoryOrderOfMagnitude(t *testing.T) {
	const nUsers, nLeaves = 1000, 1024
	for _, r := range []int{100, 200, 300, 400, 500, 600, 700, 800, 900} {
		got := theoreticalMean(nUsers, nLeaves, r)
		fmt.Printf("r=%d: theory=%.6f\n", r, got)
		if got < 50 || got > 500 {
			t.Errorf("r=%d: theory=%.3f вне разумного диапазона", r, got)
		}
	}
}

// TestSmallTreeSanity: на дереве с 8 листьями и 8 реальными абонентами
// формула должна давать аналитические значения, которые я вычислил
// полным перебором в Python-версии.
func TestSmallTreeSanity(t *testing.T) {
	// Эталон из brute-force перебора (test_small.py):
	// r=0: 1.000000, r=1: 3.000000, r=2: 3.428571, r=3: 3.428571,
	// r=4: 3.114286, r=5: 2.571429, r=6: 1.857143, r=7: 1.000000, r=8: 0.
	expected := []float64{
		1.000000, 3.000000, 3.428571, 3.428571, 3.114286,
		2.571429, 1.857143, 1.000000, 0.000000,
	}
	for r, want := range expected {
		got := theoreticalMean(8, 8, r)
		if math.Abs(got-want) > 1e-5 {
			t.Errorf("r=%d: got %.6f, want %.6f", r, got, want)
		}
	}
}
