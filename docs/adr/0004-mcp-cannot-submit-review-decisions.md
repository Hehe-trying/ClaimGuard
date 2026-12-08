# MCP cannot submit review decisions

The MCP server can search policy documents, find similar claims, triage a claim and list pending reviews, but it has no tool that submits a review decision. An AI client connected over MCP must not resolve the human step of the graph. A pending review is resumed only through the CLI or the API, which a person uses. Neither has authentication in this project, which the README states as a limitation, but no AI client is ever handed a tool to resume a review.
