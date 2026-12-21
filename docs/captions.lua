-- Pandoc filter: a paragraph that is only italic text ("*Figure 2 – ...*", "*Table 3 – ...*")
-- becomes <div class="caption">, so report.css can style captions without touching other italics.
function Para(el)
  if #el.content == 1 and el.content[1].t == "Emph" then
    return pandoc.Div(pandoc.Para(el.content[1].content), pandoc.Attr("", {"caption"}))
  end
end
