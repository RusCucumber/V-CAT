# AI-DLC and Spec-Driven Development

Kiro-style Spec Driven Development implementation on AI-DLC (AI Development Life Cycle)

## Project Context

- Steering: `.kiro/steering/`
- Specs: `.kiro/specs/`

## Development Guidelines

- Think in English, generate responses in Japanese. All Markdown content written to project files (e.g., requirements.md, design.md, tasks.md, research.md, validation reports) MUST be written in the target language configured for this specification (see spec.json.language).

## Workflow

- Spec: `/kiro:spec-init "description"` → `/kiro:spec-requirements {feature}` → `/kiro:spec-design {feature} [-y]` → `/kiro:spec-tasks {feature} [-y]`
- Impl: `/kiro:spec-impl {feature} [tasks]`
- Status: `/kiro:spec-status {feature}`

## Development Rules

- 3-phase approval: Requirements → Design → Tasks → Implementation
- Human review required each phase; use `-y` only for intentional fast-track
- Keep steering current and verify alignment with `/kiro:spec-status`
- Follow the user's instructions precisely, and within that scope act autonomously: gather the necessary context and complete the requested work end-to-end in this run, asking questions only when essential information is missing or the instructions are critically ambiguous.
