// Command science selects kernel regularization inside each outer split.
// No outer-fold target contributes to any fit or hyperparameter decision.
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

type Dataset struct {
	Kernel [][]float64 `json:"kernel"`
	Y      []float64   `json:"y"`
	Groups []string    `json:"groups"`
	Grid   []float64   `json:"ridge_grid"`
}
type Candidate struct {
	Ridge         float64   `json:"ridge"`
	ValidationMAE []float64 `json:"inner_mae_by_group"`
	Mean          float64   `json:"macro_mae"`
	SE            float64   `json:"fold_standard_error"`
}
type Fold struct {
	HeldOut     string      `json:"outer_group"`
	Inner       []string    `json:"inner_groups"`
	Grid        []Candidate `json:"grid"`
	Choice      float64     `json:"chosen_ridge"`
	Threshold   float64     `json:"one_se_cutoff"`
	Indices     []int       `json:"outer_indices"`
	MAE         float64     `json:"outer_mae"`
	BaselineMAE float64     `json:"training_mean_mae"`
}
type Report struct {
	Folds      []Fold    `json:"folds"`
	Prediction []float64 `json:"prediction"`
	MacroMAE   float64   `json:"equal_scaffold_mae"`
	MicroMAE   float64   `json:"equal_molecule_mae"`
	Baseline   float64   `json:"training_mean_macro_mae"`
}

func (d Dataset) validate() ([]string, error) {
	n := len(d.Y)
	if n == 0 || len(d.Kernel) != n || len(d.Groups) != n || len(d.Grid) == 0 {
		return nil, fmt.Errorf("require aligned kernel, groups, responses and positive ridge grid")
	}
	names := []string{}
	seen := map[string]bool{}
	for i, row := range d.Kernel {
		g := d.Groups[i]
		if g == "" || len(row) != n || math.Abs(row[i]-1) > 1e-10 {
			return nil, fmt.Errorf("invalid row %d", i)
		}
		if !seen[g] {
			names = append(names, g)
			seen[g] = true
		}
		for j, x := range row {
			if math.IsNaN(x) || x < 0 || x > 1 || (j < i && math.Abs(d.Kernel[j][i]-x) > 1e-10) {
				return nil, fmt.Errorf("invalid Tanimoto kernel at %d,%d", i, j)
			}
		}
	}
	if len(names) < 3 {
		return nil, fmt.Errorf("nested validation needs at least three scaffold groups")
	}
	for _, lambda := range d.Grid {
		if !(lambda > 0) || math.IsInf(lambda, 0) {
			return nil, fmt.Errorf("invalid regularization")
		}
	}
	sort.Strings(names)
	return names, nil
}

type model struct {
	Center  float64
	Weights []float64
	Indices []int
}

// Solve a centered target system by Cholesky factorization. The factor and
// right hand side are built exclusively from the retained row indices.
func (d Dataset) fit(indices []int, ridge float64) (model, error) {
	m := model{Indices: indices, Weights: make([]float64, len(indices))}
	if len(indices) == 0 {
		return m, fmt.Errorf("empty training set")
	}
	for _, k := range indices {
		m.Center += d.Y[k]
	}
	m.Center /= float64(len(indices))
	lower := make([][]float64, len(indices))
	for i, x := range indices {
		lower[i] = make([]float64, i+1)
		rhs := d.Y[x] - m.Center
		for j := 0; j <= i; j++ {
			v := d.Kernel[x][indices[j]]
			for k := 0; k < j; k++ {
				v -= lower[i][k] * lower[j][k]
			}
			if i == j {
				if !(v+ridge > 0) {
					return m, fmt.Errorf("non-positive Cholesky pivot at row %d", x)
				}
				lower[i][i] = math.Sqrt(v + ridge)
			} else {
				lower[i][j] = v / lower[j][j]
				rhs -= lower[i][j] * m.Weights[j]
			}
		}
		m.Weights[i] = rhs / lower[i][i]
	}
	for i := len(indices) - 1; i >= 0; i-- {
		for j := i + 1; j < len(indices); j++ {
			m.Weights[i] -= lower[j][i] * m.Weights[j]
		}
		m.Weights[i] /= lower[i][i]
	}
	return m, nil
}

func (m model) predict(row []float64) float64 {
	v := m.Center
	for i, j := range m.Indices {
		v += m.Weights[i] * row[j]
	}
	return v
}

func (d Dataset) partition(exclude, hold string) (train, test []int) {
	for i, g := range d.Groups {
		if g == exclude {
			continue
		}
		if g == hold {
			test = append(test, i)
		} else {
			train = append(train, i)
		}
	}
	return
}

func (d Dataset) evaluate(outer string, inner []string, lambda float64) (Candidate, error) {
	c := Candidate{Ridge: lambda}
	for _, hold := range inner {
		train, test := d.partition(outer, hold)
		fit, err := d.fit(train, lambda)
		if err != nil {
			return Candidate{}, err
		}
		absolute := 0.
		for _, i := range test {
			absolute += math.Abs(d.Y[i] - fit.predict(d.Kernel[i]))
		}
		c.ValidationMAE = append(c.ValidationMAE, absolute/float64(len(test)))
	}
	n := float64(len(inner))
	for _, a := range c.ValidationMAE {
		c.Mean += a / n
	}
	for _, a := range c.ValidationMAE {
		c.SE += (a - c.Mean) * (a - c.Mean)
	}
	c.SE = math.Sqrt(c.SE / (n * (n - 1)))
	return c, nil
}

func nested(d Dataset) (Report, error) {
	names, err := d.validate()
	if err != nil {
		return Report{}, err
	}
	grid := append([]float64{}, d.Grid...)
	sort.Float64s(grid)
	out := Report{Prediction: make([]float64, len(d.Y))}
	for _, outer := range names {
		fold := Fold{HeldOut: outer}
		for _, g := range names {
			if g != outer {
				fold.Inner = append(fold.Inner, g)
			}
		}
		var best Candidate
		for i, lambda := range grid {
			candidate, err := d.evaluate(outer, fold.Inner, lambda)
			if err != nil {
				return Report{}, err
			}
			fold.Grid = append(fold.Grid, candidate)
			if i == 0 || candidate.Mean < best.Mean {
				best = candidate
			}
		}
		fold.Threshold = best.Mean + best.SE
		for _, c := range fold.Grid {
			if c.Mean <= fold.Threshold {
				fold.Choice = c.Ridge
			}
		}
		train, test := d.partition("", outer)
		fit, err := d.fit(train, fold.Choice)
		if err != nil {
			return Report{}, err
		}
		fold.Indices = test
		for _, i := range test {
			out.Prediction[i] = fit.predict(d.Kernel[i])
			gap := math.Abs(d.Y[i] - out.Prediction[i])
			fold.MAE += gap / float64(len(test))
			fold.BaselineMAE += math.Abs(d.Y[i]-fit.Center) / float64(len(test))
			out.MicroMAE += gap / float64(len(d.Y))
		}
		out.MacroMAE += fold.MAE / float64(len(names))
		out.Baseline += fold.BaselineMAE / float64(len(names))
		out.Folds = append(out.Folds, fold)
	}
	return out, nil
}

func run() error {
	var d Dataset
	if err := json.NewDecoder(os.Stdin).Decode(&d); err != nil {
		return err
	}
	report, err := nested(d)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(report)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
