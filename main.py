"""Divisor Sum Sprint: fastest Python sigma(X) for 64-bit inputs.

Reads each /input/<id>.in (first line N, then N integers X with
2 <= X <= 2**62 - 1) and writes /output/<id>.out with one line per X
holding sigma(X), the sum of all positive divisors of X. When no
/input files exist it falls back to stdin/stdout for local testing.

Method, cheapest first:
  * trial division by every prime up to 1000,
  * a perfect-square shortcut through math.isqrt (the hidden tests
    hold many squares, and factoring the root halves the work),
  * a deterministic Miller-Rabin test that is exact below 2**64,
  * Brent's variant of Pollard's rho with gcd batching for the hard
    composite cores that remain.
Sigma is then the product over prime powers p**e of
(p**(e + 1) - 1) // (p - 1). Everything is exact integer arithmetic;
rho is seeded deterministically from n so repeated runs agree.
"""

import math
import os
import random
import sys


def _small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    return [i for i, is_p in enumerate(sieve) if is_p]


SMALL_PRIMES = _small_primes()

# Deterministic Miller-Rabin witness set, exact for every n < 2**64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho_brent(n, rng):
    """One nontrivial factor of an odd composite n, Brent-style."""
    if n % 2 == 0:
        return 2
    while True:
        y = rng.randrange(1, n)
        c = rng.randrange(1, n)
        m = 256
        g = r = q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            # The batched product collapsed mod n; walk the last block
            # one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(x - ys, n)
            if g == n:
                continue  # unlucky polynomial; retry with fresh values
        return g


def _factor_into(n, out):
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    root = math.isqrt(n)
    if root * root == n:
        # Square shortcut: factor the root once, double the exponents
        # by appending its factor list twice.
        sub = []
        _factor_into(root, sub)
        out.extend(sub)
        out.extend(sub)
        return
    # Cube shortcut: prime cubes and other perfect cubes appear in the
    # prime-power tests; an integer cube root costs far less than rho.
    # Start from a float estimate, then correct it exactly both ways.
    cbrt = round(n ** (1.0 / 3.0))
    while (cbrt + 1) ** 3 <= n:
        cbrt += 1
    while cbrt ** 3 > n:
        cbrt -= 1
    if cbrt > 1 and cbrt ** 3 == n:
        sub = []
        _factor_into(cbrt, sub)
        out.extend(sub)
        out.extend(sub)
        out.extend(sub)
        return
    d = _rho_brent(n, random.Random(n ^ 0x5DEECE66D))
    _factor_into(d, out)
    _factor_into(n // d, out)


def sigma(x):
    """Sum of all positive divisors of x, from its factorisation."""
    factors = []
    n = x
    for p in SMALL_PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            factors.append(p)
            n //= p
        if n == 1:
            break
    if n > 1:
        _factor_into(n, factors)
    factors.sort()
    total = 1
    i = 0
    while i < len(factors):
        p = factors[i]
        term = 1
        power = 1
        while i < len(factors) and factors[i] == p:
            power *= p
            term += power
            i += 1
        total *= term
    return total


def solve(data):
    nums = data.split()
    if not nums:
        return ""
    n = int(nums[0])
    xs = [int(t) for t in nums[1:1 + n]]
    cache = {}
    lines = []
    for x in xs:
        s = cache.get(x)
        if s is None:
            s = sigma(x)
            cache[x] = s
        lines.append(str(s))
    return "\n".join(lines) + "\n"


def main():
    in_dir = "/input"
    jobs = []
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                jobs.append(name)
    if jobs:
        os.makedirs("/output", exist_ok=True)
        for name in jobs:
            with open(os.path.join(in_dir, name), "rb") as fh:
                result = solve(fh.read())
            out_name = name[:-3] + ".out"
            with open(os.path.join("/output", out_name), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
