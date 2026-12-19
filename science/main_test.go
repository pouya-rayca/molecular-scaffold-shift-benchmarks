package main

import (
	"math"
	"reflect"
	"testing"
)

func toy() Dataset {
	return Dataset{[][]float64{{1, .3, 0, .2}, {.3, 1, .1, 0}, {0, .1, 1, .2}, {.2, 0, .2, 1}}, []float64{1, 2, 4, 0}, []string{"a", "a", "b", "c"}, []float64{1, .01, .1}}
}
func TestOuterTargetsCannotAffectSelection(t *testing.T) {
	d := toy()
	a, err := nested(d)
	if err != nil {
		t.Fatal(err)
	}
	d.Y[0] = 1000
	d.Y[1] = -500
	b, err := nested(d)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a.Folds[0].Grid, b.Folds[0].Grid) || !reflect.DeepEqual(a.Prediction[:2], b.Prediction[:2]) {
		t.Fatal("outer fold leaked into inner model")
	}
}
func TestLinearSystem(t *testing.T) {
	d := toy()
	fit, err := d.fit([]int{0, 2, 3}, .3)
	if err != nil {
		t.Fatal(err)
	}
	for i, k := range fit.Indices {
		residual := fit.predict(d.Kernel[k]) + .3*fit.Weights[i] - d.Y[k]
		if math.Abs(residual) > 1e-12 {
			t.Fatal(residual)
		}
	}
}
func TestTiePrefersLargerRidge(t *testing.T) {
	d := toy()
	d.Y = []float64{1, 1, 1, 1}
	r, _ := nested(d)
	for _, f := range r.Folds {
		if f.Choice != 1 || f.MAE != 0 {
			t.Fatal(f)
		}
	}
}
func TestTwoGroupsRejected(t *testing.T) {
	d := toy()
	d.Groups[3] = "b"
	if _, err := nested(d); err == nil {
		t.Fatal("no inner training set")
	}
}
func TestConstantOffset(t *testing.T) {
	d := toy()
	a, _ := nested(d)
	for i := range d.Y {
		d.Y[i] += 3
	}
	b, _ := nested(d)
	for i, p := range b.Prediction {
		if math.Abs(p-a.Prediction[i]-3) > 1e-11 {
			t.Fatal(p)
		}
	}
}
