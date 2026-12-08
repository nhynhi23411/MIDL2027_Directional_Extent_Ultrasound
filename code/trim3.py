BS=chr(92)
p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
a=s.index(BS+"section*{Ethics Statement}"); b=s.index(BS+"clearpage\n"+BS+"midlacknowledgments")
new=(BS+"section*{Ethics Statement}\nThis study uses released research datasets and offers no clinical recommendation; no new data were collected, no patient identifiers were accessed, and images keep their original licences.\n\n"
 +BS+"section*{Data and Code Availability}\nRepository (code, split manifests, issue log, hyperparameters, protocol, per-case results): "+BS+"href{https://github.com/nhynhi23411/MIDL2027_Directional_Extent_Ultrasound}{github.com/nhynhi23411/MIDL2027"+BS+"_Directional"+BS+"_Extent"+BS+"_Ultrasound}. Raw images are not redistributed; identifiers and hashes allow the splits to be rebuilt.\n\n"
 +BS+"section*{Use of AI tools}\nAn AI assistant (Claude, Anthropic) was used to write and run analysis scripts, draft figures and edit the text under the authors' direction; the authors checked all results and take full responsibility for the paper.\n\n")
s=s[:a]+new+s[b:]; open(p,"w",encoding="utf8").write(s)
