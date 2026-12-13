package projectsitemap

import "strings"

type routeScope struct{ origin, method string }
type compiledRoute struct {
	path     string
	segments []string
}
type routeMatcher map[routeScope][]compiledRoute

// Compile per operation, never per member or in a persistent cache. Equal
// declarations share a route identity even when their provenance differs.
func newRouteMatcher(rules []Rule) routeMatcher {
	matcher := routeMatcher{}
	for _, rule := range rules {
		scope := routeScope{rule.Origin, rule.Method}
		matcher[scope] = append(matcher[scope], compiledRoute{rule.Path, strings.Split(rule.Path, "/")})
	}
	return matcher
}

func (r compiledRoute) matches(segments []string) bool {
	if len(r.segments) != len(segments) {
		return false
	}
	for i, segment := range r.segments {
		if strings.HasPrefix(segment, "{") {
			if segments[i] == "" {
				return false
			}
		} else if segment != segments[i] {
			return false
		}
	}
	return true
}

func (m routeMatcher) routeFor(origin, method, path string) (string, bool) {
	rules := m[routeScope{origin, method}]
	if len(rules) == 0 {
		return path, false
	}
	segments := strings.Split(path, "/")
	found := ""
	ambiguous := false
	for _, rule := range rules {
		// A concrete declaration wins even after multiple template matches.
		if rule.path == path {
			return path, false
		}
		if rule.matches(segments) {
			if found != "" && found != rule.path {
				ambiguous = true
			}
			found = rule.path
		}
	}
	if found != "" && !ambiguous {
		return found, false
	}
	return path, ambiguous
}

func (m routeMatcher) eachMatch(origin, method, path string, visit func(string)) {
	segments := strings.Split(path, "/")
	for _, rule := range m[routeScope{origin, method}] {
		if rule.path == path || rule.matches(segments) {
			visit(rule.path)
		}
	}
}
