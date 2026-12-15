package artifactops

// Rule inputs are closed scalars. No truthiness, string parsing or numeric
// coercion is permitted, including when a condition tests inequality.
func valueType(v any) string {
	switch v.(type) {
	case string:
		return "string"
	case bool:
		return "boolean"
	case int32:
		return "integer"
	}
	return ""
}

func validComparison(kind, op string) bool {
	switch kind {
	case "string", "boolean":
		return op == "eq" || op == "ne"
	case "integer":
		return op == "eq" || op == "ne" || op == "ge" || op == "gt" || op == "le" || op == "lt"
	}
	return false
}

func matchesValue(input any, op string, operand any) bool {
	kind := valueType(input)
	if kind != valueType(operand) || !validComparison(kind, op) {
		return false
	}
	switch op {
	case "eq":
		return input == operand
	case "ne":
		return input != operand
	}
	x, y := input.(int32), operand.(int32)
	switch op {
	case "ge":
		return x >= y
	case "gt":
		return x > y
	case "le":
		return x <= y
	case "lt":
		return x < y
	}
	return false
}
