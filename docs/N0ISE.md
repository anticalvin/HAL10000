# HAL × n0ise

Source: https://github.com/anticalvin/newn0ise (docs/design-api.md, docs/MODELING_AGENT.md, docs/creator-kit/vector-guide.md).

SVG, native vector definitions and DesignSpec v1 are separate representations, not pixel-identical. SVG is a poster; vector JSON is a geometry layer; spec is input to the native compiler.

From a configured newn0ise checkout:

- `node tools/design/cli.mjs make /path/to/hal-poster.spec.json --out hal-art`
- `node tools/model.mjs part.pipe --render part.png --svg part.svg --out part.glb --report`

Open the resulting project.n0studio.json in Studio. Future adapter: discover MCP tools via tools/list on a user-configured authenticated server, allowlist create_studio_design and revise_studio_design, use expectedRevision, inspect warnings, require acceptance. Never run arbitrary generated shell commands. Static Pages cannot launch local CLI processes. No live MCP server is connected.

Default vector sample validated against the upstream validator. Browser import and CLI compilation remain unverified.
