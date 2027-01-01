---
layout: page
permalink: /blog/
title: blogs
nav: true
nav_order: 1
wide: true
pagination:
  enabled: false
---

{% assign public_posts = site.posts | where_exp: "post", "post.draft != true" | sort: "date" | reverse %}
{% assign research_count = public_posts | where: "post_type", "research" | size %}
{% assign tutorial_count = public_posts | where: "post_type", "tutorial" | size %}
{% assign technical_note_count = public_posts | where: "post_type", "technical-note" | size %}

<h1>SPML Lab Blog</h1>

<p class="site-lead">Research updates, tutorials, and technical notes from SPML Lab.</p>

<nav class="site-keys" aria-label="Post types">
  <a href="{{ '/blog/type/research/' | relative_url }}">Research {{ research_count }}</a>
  <a href="{{ '/blog/type/tutorial/' | relative_url }}">Tutorials {{ tutorial_count }}</a>
  <a href="{{ '/blog/type/technical-note/' | relative_url }}">Technical notes {{ technical_note_count }}</a>
</nav>

<nav class="site-keys" aria-label="Topics">
  {% for category in site.data.blog_categories %}
    {% assign topic_posts = public_posts | where_exp: "post", "post.categories contains category.slug" %}
    {% if topic_posts.size > 0 %}<a href="#{{ category.slug }}">{{ category.title | escape }} {{ topic_posts.size }}</a>{% endif %}
  {% endfor %}
</nav>

{% include post_list.liquid posts=public_posts by_topic=true %}
