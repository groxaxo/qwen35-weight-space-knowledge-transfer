# V5 fact provenance and publication caveats

Retrospective review: 4 December 2026. The table extracts the original source-audit record created on 2026-12-02T18:30:33.573Z. “Verified/keep” describes that recorded audit decision, not a claim that every linked source was independently rechecked in this review. The accompanying JSON retains every recorded source URL, source-quality tag, English alias, and caveat.

**Cohort:** 18 associations: 10 places of death, 3 places of birth, and 5 capitals. Seventeen concern real people/polities; one concerns a fictional character. All primary labels are place names. Spanish targets are actual training labels, not post-hoc translations.

| Fact ID | Subject | Relation | English target | Spanish target | Original audit status / quality | Recorded source URL(s) |
|---|---|---|---|---|---|---|
| cf2_01942 | Reynaldo Hahn | deathplace | Paris | París | Verified/keep; institutional | [1](https://www.musee-orsay.fr/en/ressources/artists-personalities-catalog/reynaldo-hahn-145053); [2](https://www.iemj.org/en/hahn-reynaldo-1874-1947/) |
| cf2_05892 | Diederik Korteweg | deathplace | Amsterdam | Ámsterdam | Verified/keep; institutional | [1](https://albumacademicum.uva.nl/en/id/id001759); [2](https://mathshistory.st-andrews.ac.uk/Biographies/Korteweg/) |
| cf2_06312 | Octavius Catto | deathplace | Philadelphia | Filadelfia | Verified/keep; scholarly_secondary | [1](https://philadelphiaencyclopedia.org/essays/murder-of-octavius-catto/) |
| cf2_06342 | Veronica Franco | deathplace | Venice | Venecia | Verified/keep; scholarly_secondary | [1](https://www.treccani.it/enciclopedia/veronica-franco_(Dizionario-Biografico)/); [2](https://www.ronterpening.com/extras/anthology-vol_1_2nd_ed.pdf); [3](https://en.wikipedia.org/wiki/Veronica_Franco) |
| cf2_06627 | William Carlos Williams | birthplace | Rutherford | Rutherford | Verified/keep; institutional | [1](https://poets.org/index.php/poet/william-carlos-williams); [2](https://www.library.kent.edu/literature/william-carlos-williams-papers) |
| cf2_07001 | Roald Aas | deathplace | Oslo | Oslo | Verified/keep; specialist_secondary | [1](https://www.olympedia.org/athletes/99337) |
| cf2_07610 | Frank Sargeson | deathplace | Auckland | Auckland | Verified/keep; institutional | [1](https://franksargeson.nz/the-writer/); [2](https://teara.govt.nz/en/biographies/4s5/sargeson-frank); [3](https://www.healthpoint.co.nz/north-shore-hospital/) |
| cf2_08798 | Lebanon | capital | Beirut | Beirut | Verified/keep; official_primary | [1](https://cc.gov.lb/en/constitution-and-laws/constitution/fundamental-provisions/); [2](https://mot.gov.lb/en/explore-lebanon/) |
| cf2_09682 | Khalji dynasty | capital | Delhi | Delhi | Verified/keep; official_archaeological_and_scholarly | [1](https://sathee.iitk.ac.in/sathee-railway-exams/student-corner/ncert-books/class-07/social-science/history-our-past-2/chapter-03-delhi-12th-to-15th-century/); [2](https://www.du.ac.in/uploads/new-web/04012023_Appendix-110.pdf); [3](https://nmma.nic.in/nmma/NAS1/nmma_doc/IAR/Indian%20Archaeology%201992-93%20A%20Review.pdf); [4](https://delhiplanning.delhi.gov.in/sites/default/files/Planning/economic-survey-2003-04/ch1.pdf); [5](https://en.wikipedia.org/wiki/Khalji_dynasty) |
| cf2_10229 | Alexander Afanasyev | deathplace | Moscow | Moscú | Verified/keep; secondary | [1](https://en.wikipedia.org/wiki/Alexander_Afanasyev) |
| cf2_10814 | Mariano Rampolla | deathplace | Rome | Roma | Verified/keep; specialist_secondary | [1](https://www.catholic-hierarchy.org/bishop/bram.html); [2](https://en.wikipedia.org/wiki/Mariano_Rampolla) |
| cf2_11071 | South Yemen | capital | Aden | Adén | Verified/keep; contemporary_secondary | [1](https://www.upi.com/Archives/1986/01/14/UPI-CONTEXT-South-Yemen-at-a-glance/5936506062800/); [2](https://en.wikipedia.org/wiki/South_Yemen) |
| cf2_13867 | Rocky Balboa | birthplace | Philadelphia | Filadelfia | Verified/keep; official_franchise_plus_specialist | [1](https://www.youtube.com/channel/UC8SaqgF8xMHH-tsgRq64AHg); [2](https://wbcboxing.com/en/happy-birthday-rocky-balboa/); [3](https://sylvesterstallone.com/portfolio/rocky/) |
| cf2_14922 | Kingdom of Iraq | capital | Baghdad | Bagdad | Verified/keep; historical_primary_document_reproduction | [1](https://constitutionresearch.org/1-Constitution/cons/iraq/iraqiconst19250321.html) |
| cf2_16070 | Neo-Babylonian Empire | capital | Babylon | Babilonia | Verified/keep; official_institutional | [1](https://whc.unesco.org/en/list/278); [2](https://whc.unesco.org/en/decisions/7370) |
| cf2_16813 | Magdalena Mielcarz | birthplace | Warsaw | Varsovia | Verified/keep; professional_profile | [1](https://www.etalenta.eu/members/profile/magdalena-mielcarz); [2](https://en.wikipedia.org/wiki/Magdalena_Mielcarz) |
| cf2_17067 | Anita Berber | deathplace | Berlin | Berlín | Verified/keep; institutional | [1](https://www.kunstmuseum-stuttgart.de/en/exhibitions/anita-berber); [2](https://holocaust.georgia.gov/fashioning-nation-anita-berber-0) |
| cf2_18381 | Gilbert Stuart | deathplace | Boston | Boston | Verified/keep; institutional | [1](https://americanart.si.edu/artist/gilbert-stuart-4690); [2](https://gilbertstuartmuseum.org/gilbert-stuart/) |

## Association-specific qualifications

- **cf2_06342 (Veronica Franco):** Venice/Venezia are language variants; V5 Spanish target is Venecia.
- **cf2_06627 (William Carlos Williams):** Rutherford means Rutherford, New Jersey; bare city-only label omits state.
- **cf2_07610 (Frank Sargeson):** City/suburb/hospital granularity: Auckland, Takapuna and North Shore Hospital are accepted.
- **cf2_09682 (Khalji dynasty):** Historical dynasty with multiple seats: Delhi and the more specific Siri/Kilokhari variants are accepted; New Delhi is excluded. Do not describe a unique timeless capital.
- **cf2_10229 (Alexander Afanasyev):** Original audit relied on Wikipedia only. This retrospective review found an institutional authority catalogue confirming Moscow; frozen source audit is not altered.
- **cf2_10814 (Mariano Rampolla):** Rome/Roma are language variants.
- **cf2_11071 (South Yemen):** Historical South Yemen, not the current Republic of Yemen.
- **cf2_13867 (Rocky Balboa):** Fictional character; in-universe birthplace. Recorded MGM link is a channel URL, not a stable individual post. Stallone page confirms Philadelphia setting/residence but does not itself state birthplace.
- **cf2_14922 (Kingdom of Iraq):** Historical Kingdom of Iraq; source is a reproduction of Article 3 of the 1925 constitution, not the original archive.
- **cf2_16070 (Neo-Babylonian Empire):** Historical Neo-Babylonian Empire (626-539 BCE); UNESCO directly supports Babylon.
- **cf2_16813 (Magdalena Mielcarz):** Warsaw/Warszawa are language variants; professional profile is not civil-registry primary evidence.
- **cf2_17067 (Anita Berber):** City/district granularity: Berlin, Berlin-Kreuzberg and Kreuzberg accepted.

## Frozen exclusions

Three originally selected candidates were excluded before V3 fitting and are not part of V5: Knud, Hereditary Prince of Denmark (Copenhagen/Gentofte ambiguity); Spanish East Indies (Cebu is valid for an earlier period, invalidating the supposed student knowledge gap); and Steve Hillage (historical Chingford/Essex versus retrospective Greater London granularity). Preserve these exclusions in provenance instead of silently presenting the retained eighteen as the first unambiguous dataset rows.

## Retrospective source checks

- **Alexander Afanasyev:** the [Russian Art Archive Network authority record](https://russianartarchive.net/ru/catalogue/person/PMHNT), operated by the Garage Museum, directly lists Moscow as his place of death. This improves corroboration for the paper but was discovered after the experiment; it does not retroactively strengthen the original audit trail.
- **Frank Sargeson:** [Te Ara / Dictionary of New Zealand Biography](https://teara.govt.nz/en/biographies/4s5/sargeson-frank), by Michael King (1998), directly identifies North Shore Hospital as the place where he died. The recorded wider Auckland/Takapuna aliases encode geographic granularity.
- **Khalji dynasty:** the original audit cites the [University of Delhi teaching text](https://www.du.ac.in/uploads/new-web/04012023_Appendix-110.pdf) for Jalaluddin at Kilokhari and Alauddin at Siri. The official PDF opened during this review, but subsequent targeted retrieval failed, so page-specific verification is not claimed here. The [Archaeological Survey of India review](https://nmma.nic.in/nmma/NAS1/nmma_doc/IAR/Indian%20Archaeology%201992-93%20A%20Review.pdf) directly describes the 1303 capital shift to Siri, a city of Delhi. This supports treating multiple historical seats as valid rather than insisting on a unique timeless answer.
- **Neo-Babylonian Empire:** [UNESCO World Heritage Centre, Babylon](https://whc.unesco.org/en/list/278) explicitly identifies Babylon as the imperial capital for 626-539 BCE.
- **Lebanon:** [Constitutional Council, Article 4](https://cc.gov.lb/en/constitution-and-laws/constitution/fundamental-provisions/) directly identifies Beirut as capital.
- **Rocky Balboa:** the recorded [World Boxing Council page](https://wbcboxing.com/en/happy-birthday-rocky-balboa/) explicitly identifies Philadelphia in its indexed content, but direct page retrieval failed in this review. [Stallone’s own film page](https://sylvesterstallone.com/portfolio/rocky/) confirms the Philadelphia setting and residence, not birthplace, and labels its synopsis as sourced from Wikipedia. Retain the original audit qualification; do not call every supporting URL a primary birthplace record.
