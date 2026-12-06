/** Design tokens: dark theme, one sans family (Space Grotesk) + one monospace (JetBrains Mono). */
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
      sae: '#c8f560',       // the model with the SAE spliced in (15.6:1)
      relu: '#7cc4ff',      // ReLU SAE (10.5:1)
      topk: '#c8f560',      // TopK SAE (15.6:1)
      jump: '#c9a2ff',      // JumpReLU SAE (9.5:1)
      // outcome roles
      good: '#6fe0a8',      // improved / prediction preserved
      bad: '#ff8f7d',       // worse / prediction changed
      warn: '#f2c46d',      // not creditable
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
