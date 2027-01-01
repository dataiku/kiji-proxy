package server

import (
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// parseTrustedProxies turns the configured trusted-proxy entries (single IPs or
// CIDR ranges, e.g. "10.0.0.5" or "10.0.0.0/8") into prefixes. Empty entries are
// skipped; anything else that does not parse is an error so a typo fails at
// startup instead of silently trusting nobody.
func parseTrustedProxies(entries []string) ([]netip.Prefix, error) {
	var prefixes []netip.Prefix
	for _, raw := range entries {
		entry := strings.TrimSpace(raw)
		if entry == "" {
			continue
		}
		if strings.Contains(entry, "/") {
			p, err := netip.ParsePrefix(entry)
			if err != nil {
				return nil, fmt.Errorf("invalid trusted proxy %q: %w", entry, err)
			}
			// Peers are unmapped before matching (see isTrustedProxy), so an
			// IPv4-mapped range such as ::ffff:10.0.0.0/104 must become its
			// IPv4 equivalent (10.0.0.0/8) or it would never match.
			if p.Addr().Is4In6() && p.Bits() >= 96 {
				p = netip.PrefixFrom(p.Addr().Unmap(), p.Bits()-96)
			}
			prefixes = append(prefixes, p.Masked())
			continue
		}
		addr, err := netip.ParseAddr(entry)
		if err != nil {
			return nil, fmt.Errorf("invalid trusted proxy %q: %w", entry, err)
		}
		addr = addr.Unmap()
		prefixes = append(prefixes, netip.PrefixFrom(addr, addr.BitLen()))
	}
	return prefixes, nil
}

// isTrustedProxy reports whether addr belongs to one of the trusted proxies.
func (s *Server) isTrustedProxy(addr netip.Addr) bool {
	addr = addr.Unmap()
	for _, p := range s.trustedProxies {
		if p.Contains(addr) {
			return true
		}
	}
	return false
}

// clientIP is the key for the rate limiter.
//
// It starts from the TCP peer. r.RemoteAddr is "host:port", and the port is the
// client's ephemeral source port, so using it whole would give every new
// connection a fresh burst. A value that is not host:port (a bare address, or a
// Unix-socket name) is kept as-is.
//
// X-Forwarded-For is a client-controlled header, so it is only consulted when
// the peer is a configured trusted proxy (KIJI_TRUSTED_PROXIES, typically the
// reverse proxy in front of a Linux server deployment). The header is then read
// right to left, skipping trusted hops, and the first address that is not a
// trusted proxy is the client. Entries to its left were supplied by the client
// and are ignored, so a client cannot pick its own rate-limit key or spend
// another client's budget. With no trusted proxies configured (the default, and
// the desktop app) the header is never read.
func (s *Server) clientIP(r *http.Request) string {
	peer := r.RemoteAddr
	if host, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		peer = host
	}
	if len(s.trustedProxies) == 0 {
		return peer
	}
	peerAddr, err := netip.ParseAddr(peer)
	if err != nil || !s.isTrustedProxy(peerAddr) {
		return peer
	}

	// Multiple X-Forwarded-For headers are equivalent to one comma-joined list.
	var hops []string
	for _, v := range r.Header.Values("X-Forwarded-For") {
		hops = append(hops, strings.Split(v, ",")...)
	}
	for i := len(hops) - 1; i >= 0; i-- {
		addr, ok := parseForwardedAddr(hops[i])
		if !ok {
			// Garbage from an untrusted hop: stop rather than skip past it, and
			// fall back to the proxy's own address.
			return peerAddr.Unmap().String()
		}
		if !s.isTrustedProxy(addr) {
			return addr.Unmap().String()
		}
	}
	// Every hop was a trusted proxy (or the header was absent).
	return peerAddr.Unmap().String()
}

// parseForwardedAddr parses one X-Forwarded-For entry. It accepts a bare
// address and, leniently, the "ip:port" / "[ipv6]:port" forms some proxies emit.
func parseForwardedAddr(raw string) (netip.Addr, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return netip.Addr{}, false
	}
	if addr, err := netip.ParseAddr(s); err == nil {
		return addr, true
	}
	if ap, err := netip.ParseAddrPort(s); err == nil {
		return ap.Addr(), true
	}
	return netip.Addr{}, false
}
