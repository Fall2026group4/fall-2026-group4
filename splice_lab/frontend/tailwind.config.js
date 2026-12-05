/** Splice Lab design tokens (Phase 3). One family (Space Grotesk) + one monospace (JetBrains Mono).
 *  Colour roles, not decoration: every hue below has exactly one meaning on the page. */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      bg: '#0b0b0d',        // page
      s1: '#121216',        // surface
      s2: '#19191e',        // raised surface / hover
      line: '#26262d',      // hairlines
      line2: '#3a3a44',     // strong lines, focus outlines at rest
      fg: '#ededf0',        // primary text (16.8:1 on bg)
      mute: '#a7a7b2',      // secondary text (8.3:1)
      faint: '#868692',     // tertiary text, AA (5.5:1 on bg, 4.9:1 on s2)
      // data roles
      orig: '#ededf0',      // the original model
      sae: '#c8f560',       // SAE-spliced arm; also the LIVE accent (15.6:1)
      rand: '#b3a6ff',      // norm-matched random-error control (9.2:1)
      ident: '#868692',     // identity control
      // outcome roles
      good: '#6fe0a8',      // improved
      bad: '#ff8f7d',       // regressed
      warn: '#f2c46d',      // inconclusive / not creditable / fragile
    },
    fontFamily: {
      sans: ['"Space Grotesk Variable"', 'system-ui', 'sans-serif'],
      mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
    },
    fontSize: {
      xs: ['12.5px', '18px'],
      sm: ['14px', '21px'],
      base: ['16px', '25px'],
      lg: ['18.5px', '28px'],
      xl: ['22px', '30px'],
      '2xl': ['28px', '34px'],
      '3xl': ['38px', '44px'],
    },
    borderRadius: { none: '0', sm: '4px', DEFAULT: '8px', lg: '12px', full: '999px' },
    extend: { maxWidth: { page: '1180px', prose: '68ch' } },
  },
  plugins: [],
};
