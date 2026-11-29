---
layout: page
permalink: /research/
title: Research
description: Research projects I have led or contributed to.
nav: true
nav_order: 1
---

{% for group in site.data.projects %}
<h2 class="project-section">{{ group.section }}</h2>
{% if group.subtitle %}<p class="project-section-sub">{{ group.subtitle }}</p>{% endif %}

{% for p in group.projects %}
{% include project_card.html project=p %}
{% endfor %}

{% for sub in group.subgroups %}
<h3 class="project-subsection">{{ sub.name }}</h3>
{% if sub.subtitle %}<p class="project-section-sub">{{ sub.subtitle }}</p>{% endif %}
{% for p in sub.projects %}
{% include project_card.html project=p %}
{% endfor %}
{% endfor %}
{% endfor %}

<h2 class="project-section">Open Source</h2>
<p class="project-section-sub">More on <a href="https://github.com/{{ site.github_username }}">GitHub</a>.</p>
<ul class="project-bullets">
  <li><a href="https://github.com/Kazawaryu/OptAdDatasets">OptAdDatasets</a> — dataset optimization by complexity, quality, and uncertainty</li>
  <li><a href="https://github.com/Kazawaryu/CARLA_ADA">CARLA-ADA</a> — active data acquisition tool for the CARLA simulator</li>
</ul>
